use std::sync::Arc;
use std::time::Duration;

use torcular_display::{Bpc, ImageColorSpace, ImageData, ImageFilter};
use torcular_render::{decode_image_pixels, with_image_decode_cap, with_render_deadline};

const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_BITS: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const AC_VALUES: [u8; 1] = [0];

fn dc_codes() -> Vec<(u32, u8)> {
    let mut codes = Vec::new();
    let mut code = 0u32;
    for (index, &count) in DC_BITS.iter().enumerate() {
        let len = (index + 1) as u8;
        for _ in 0..count {
            codes.push((code, len));
            code += 1;
        }
        code <<= 1;
    }
    assert_eq!(codes.len(), DC_VALUES.len());
    codes
}

struct BitWriter {
    out: Vec<u8>,
    buffer: u32,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buffer: 0,
            bits: 0,
        }
    }

    fn write(&mut self, code: u32, len: u8) {
        for shift in (0..len).rev() {
            self.buffer = (self.buffer << 1) | ((code >> shift) & 1);
            self.bits += 1;
            if self.bits == 8 {
                let byte = self.buffer as u8;
                self.out.push(byte);
                if byte == 0xFF {
                    self.out.push(0x00);
                }
                self.buffer = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(&mut self) {
        if self.bits != 0 {
            let pad = 8 - self.bits;
            self.write((1 << pad) - 1, pad);
        }
    }
}

fn marker(out: &mut Vec<u8>, code: u8, payload: &[u8]) {
    out.push(0xFF);
    out.push(code);
    let len = (payload.len() + 2) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
}

fn dqt_payload() -> Vec<u8> {
    let mut payload = vec![0u8];
    payload.extend(std::iter::repeat(1u8).take(64));
    payload
}

fn dht_payload() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.push(0x00);
    payload.extend_from_slice(&DC_BITS);
    payload.extend_from_slice(&DC_VALUES);
    payload.push(0x10);
    payload.extend_from_slice(&AC_BITS);
    payload.extend_from_slice(&AC_VALUES);
    payload
}

struct ComponentSpec {
    id: u8,
    h: u8,
    v: u8,
}

fn sof_payload(
    progressive: bool,
    width: u16,
    height: u16,
    components: &[ComponentSpec],
) -> Vec<u8> {
    let marker = if progressive { 0xC2 } else { 0xC0 };
    let mut payload = Vec::new();
    payload.push(8);
    payload.extend_from_slice(&height.to_be_bytes());
    payload.extend_from_slice(&width.to_be_bytes());
    payload.push(components.len() as u8);
    for component in components {
        payload.push(component.id);
        payload.push((component.h << 4) | component.v);
        payload.push(0);
    }
    marker_payload(marker, payload)
}

fn marker_payload(code: u8, payload: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    marker(&mut out, code, &payload);
    out
}

fn sos_payload(components: &[u8], ss: u8, se: u8, ah_al: u8) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.push(components.len() as u8);
    for &id in components {
        payload.push(id);
        payload.push(0);
    }
    payload.push(ss);
    payload.push(se);
    payload.push(ah_al);
    let mut out = Vec::new();
    marker(&mut out, 0xDA, &payload);
    out
}

fn dc_target(component: usize, block_x: usize, block_y: usize) -> i32 {
    let seed = (block_x * 37 + block_y * 53 + component * 97) % 401;
    seed as i32 - 200
}

fn encode_dc_block(
    bw: &mut BitWriter,
    codes: &[(u32, u8)],
    predictor: &mut i32,
    target: i32,
    ac: bool,
) {
    let diff = target - *predictor;
    *predictor = target;
    let category = if diff == 0 {
        0u8
    } else {
        (32 - diff.unsigned_abs().leading_zeros()) as u8
    };
    let (code, len) = codes[usize::from(category)];
    bw.write(code, len);
    if category > 0 {
        let amplitude = if diff > 0 {
            diff as u32
        } else {
            (diff + (1 << category) - 1) as u32
        };
        bw.write(amplitude, category);
    }
    if ac {
        bw.write(0, 1);
    }
}

fn block_geometry(components: &[(u8, u8, u8)], width: u16, height: u16) -> (u16, u16) {
    let h_max = components.iter().map(|c| c.1).max().unwrap() as u32;
    let v_max = components.iter().map(|c| c.2).max().unwrap() as u32;
    let mcu_w = (u32::from(width) + h_max * 8 - 1) / (h_max * 8);
    let mcu_h = (u32::from(height) + v_max * 8 - 1) / (v_max * 8);
    (mcu_w as u16, mcu_h as u16)
}

fn baseline_jpeg(width: u16, height: u16, components: &[ComponentSpec]) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    marker(&mut out, 0xDB, &dqt_payload());
    marker(
        &mut out,
        0xC0,
        &sof_payload(false, width, height, components)[4..],
    );
    marker(&mut out, 0xC4, &dht_payload());
    out.extend_from_slice(&sos_payload(
        &components.iter().map(|c| c.id).collect::<Vec<_>>(),
        0,
        63,
        0,
    ));
    let codes = dc_codes();
    let geometry: Vec<(u8, u8, u8)> = components.iter().map(|c| (c.id, c.h, c.v)).collect();
    let (mcu_w, mcu_h) = block_geometry(&geometry, width, height);
    let mut bw = BitWriter::new();
    let mut predictors = vec![0i32; components.len()];
    for mcu_y in 0..usize::from(mcu_h) {
        for mcu_x in 0..usize::from(mcu_w) {
            for (index, component) in components.iter().enumerate() {
                for v in 0..usize::from(component.v) {
                    for h in 0..usize::from(component.h) {
                        let bx = mcu_x * usize::from(component.h) + h;
                        let by = mcu_y * usize::from(component.v) + v;
                        encode_dc_block(
                            &mut bw,
                            &codes,
                            &mut predictors[index],
                            dc_target(index, bx, by),
                            true,
                        );
                    }
                }
            }
        }
    }
    bw.finish();
    out.extend_from_slice(&bw.out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn progressive_jpeg(width: u16, height: u16, components: &[ComponentSpec]) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    marker(&mut out, 0xDB, &dqt_payload());
    marker(
        &mut out,
        0xC2,
        &sof_payload(true, width, height, components)[4..],
    );
    marker(&mut out, 0xC4, &dht_payload());
    let codes = dc_codes();
    let geometry: Vec<(u8, u8, u8)> = components.iter().map(|c| (c.id, c.h, c.v)).collect();
    let (mcu_w, mcu_h) = block_geometry(&geometry, width, height);
    let ids: Vec<u8> = components.iter().map(|c| c.id).collect();

    out.extend_from_slice(&sos_payload(&ids, 0, 0, 0));
    let mut bw = BitWriter::new();
    let mut predictors = vec![0i32; components.len()];
    for mcu_y in 0..usize::from(mcu_h) {
        for mcu_x in 0..usize::from(mcu_w) {
            for (index, component) in components.iter().enumerate() {
                for v in 0..usize::from(component.v) {
                    for h in 0..usize::from(component.h) {
                        let bx = mcu_x * usize::from(component.h) + h;
                        let by = mcu_y * usize::from(component.v) + v;
                        encode_dc_block(
                            &mut bw,
                            &codes,
                            &mut predictors[index],
                            dc_target(index, bx, by),
                            false,
                        );
                    }
                }
            }
        }
    }
    bw.finish();
    out.extend_from_slice(&bw.out);

    for component in components {
        out.extend_from_slice(&sos_payload(&[component.id], 1, 63, 0));
        let mut bw = BitWriter::new();
        let block_w = usize::from(mcu_w) * usize::from(component.h);
        let block_h = usize::from(mcu_h) * usize::from(component.v);
        for _ in 0..block_w * block_h {
            bw.write(0, 1);
        }
        bw.finish();
        out.extend_from_slice(&bw.out);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn sequential_multiscan_jpeg(width: u16, height: u16, components: &[ComponentSpec]) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    marker(&mut out, 0xDB, &dqt_payload());
    marker(
        &mut out,
        0xC0,
        &sof_payload(false, width, height, components)[4..],
    );
    marker(&mut out, 0xC4, &dht_payload());
    let codes = dc_codes();
    let geometry: Vec<(u8, u8, u8)> = components.iter().map(|c| (c.id, c.h, c.v)).collect();
    let (mcu_w, mcu_h) = block_geometry(&geometry, width, height);
    for (index, component) in components.iter().enumerate() {
        out.extend_from_slice(&sos_payload(&[component.id], 0, 63, 0));
        let mut bw = BitWriter::new();
        let mut predictor = 0i32;
        let block_w = usize::from(mcu_w) * usize::from(component.h);
        let block_h = usize::from(mcu_h) * usize::from(component.v);
        for block_y in 0..block_h {
            for block_x in 0..block_w {
                encode_dc_block(
                    &mut bw,
                    &codes,
                    &mut predictor,
                    dc_target(index, block_x, block_y),
                    true,
                );
            }
        }
        bw.finish();
        out.extend_from_slice(&bw.out);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn decode_full(data: &[u8]) -> (Vec<u8>, u16, u16, jpeg_decoder::PixelFormat) {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
    let pixels = decoder.decode().expect("full decode");
    let info = decoder.info().expect("info");
    (pixels, info.width, info.height, info.pixel_format)
}

fn decode_staged(
    data: &[u8],
    band_rows: u16,
    scaled: Option<(u16, u16)>,
) -> (
    Vec<u8>,
    u16,
    u16,
    jpeg_decoder::PixelFormat,
    Vec<(u32, u32)>,
) {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
    if let Some((width, height)) = scaled {
        decoder.scale(width, height).expect("scale");
    }
    let (width, height, format) = {
        if scaled.is_none() {
            decoder.read_info().expect("read_info");
        }
        let info = decoder.info().expect("info");
        (info.width, info.height, info.pixel_format)
    };
    let bytes_per_pixel = format.pixel_bytes();
    let mut output = Vec::new();
    let mut bands = Vec::new();
    decoder
        .decode_with_bands(band_rows, |band| {
            assert_eq!(band.width, u32::from(width));
            assert!(band.height <= u32::from(band_rows));
            assert_eq!(
                band.data.len(),
                band.width as usize * band.height as usize * bytes_per_pixel
            );
            output.extend_from_slice(band.data);
            bands.push((band.y, band.height));
            true
        })
        .expect("staged decode");
    assert_eq!(
        output.len(),
        usize::from(width) * usize::from(height) * bytes_per_pixel
    );
    (output, width, height, format, bands)
}

fn assert_bands_cover(bands: &[(u32, u32)], height: u16) {
    let mut next_y = 0u32;
    for &(y, rows) in bands {
        assert_eq!(y, next_y);
        assert!(rows > 0);
        next_y += rows;
    }
    assert_eq!(next_y, u32::from(height));
}

fn dct_image(data: Vec<u8>, width: u32, height: u32, color_space: ImageColorSpace) -> ImageData {
    ImageData {
        lab: false,
        width,
        height,
        bits_per_component: 8,
        color_space,
        filter: ImageFilter::Dct,
        data: Arc::new(data),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    }
}

fn reference_rgba(data: &[u8], scale: Option<jpeg_decoder::DecodeScale>) -> (u32, u32, Vec<u8>) {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
    if let Some(scale) = scale {
        decoder.set_scale(scale).expect("reference scale");
    }
    let pixels = decoder.decode().expect("reference decode");
    let info = decoder.info().expect("reference info");
    let mut rgba = Vec::with_capacity(pixels.len() / info.pixel_format.pixel_bytes() * 4);
    match info.pixel_format {
        jpeg_decoder::PixelFormat::L8 => {
            for value in pixels {
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
        jpeg_decoder::PixelFormat::RGB24 => {
            for pixel in pixels.chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
        }
        jpeg_decoder::PixelFormat::CMYK32 => panic!("unexpected CMYK reference conversion"),
        jpeg_decoder::PixelFormat::L16 => panic!("unexpected 16-bit JPEG"),
    }
    (u32::from(info.width), u32::from(info.height), rgba)
}

#[test]
fn staged_bands_match_full_for_all_sampling_layouts() {
    let layouts: [[ComponentSpec; 3]; 3] = [
        [
            ComponentSpec { id: 1, h: 1, v: 1 },
            ComponentSpec { id: 2, h: 1, v: 1 },
            ComponentSpec { id: 3, h: 1, v: 1 },
        ],
        [
            ComponentSpec { id: 1, h: 2, v: 1 },
            ComponentSpec { id: 2, h: 1, v: 1 },
            ComponentSpec { id: 3, h: 1, v: 1 },
        ],
        [
            ComponentSpec { id: 1, h: 1, v: 2 },
            ComponentSpec { id: 2, h: 1, v: 1 },
            ComponentSpec { id: 3, h: 1, v: 1 },
        ],
    ];
    for components in &layouts {
        for data in [
            baseline_jpeg(43, 35, components),
            progressive_jpeg(43, 35, components),
        ] {
            let (full, _, fh, _) = decode_full(&data);
            let (staged, _, _, _, bands) = decode_staged(&data, 6, None);
            assert_bands_cover(&bands, fh);
            assert_eq!(staged, full);
        }
    }
}

#[test]
fn staged_matches_full_for_checked_in_jpeg_fixture() {
    let data = include_bytes!("fixtures/embedded-icc-gray.jpg");
    let (full, fw, fh, ff) = decode_full(data);
    let (staged, sw, sh, sf, bands) = decode_staged(data, 2, None);
    assert_eq!((sw, sh, sf), (fw, fh, ff));
    assert_bands_cover(&bands, fh);
    assert_eq!(staged, full);
}

#[test]
fn expired_deadline_rejects_jpx_jbig2_and_ccitt_before_decode() {
    let jpx = ImageData {
        lab: false,
        width: 64,
        height: 64,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Jpx,
        data: Arc::new(include_bytes!("fixtures/jpx-rgb.jp2").to_vec()),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    assert!(decode_image_pixels(&jpx, 0, Bpc::Off).is_some());
    let jbig_bytes = include_bytes!("fixtures/jbig2-generic-template0.jbig2");
    let jbig = ImageData {
        lab: false,
        width: 64,
        height: 64,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Jbig2 { globals: None },
        data: Arc::new(jbig_bytes[13..].to_vec()),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let ccitt = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Ccitt {
            k: -1,
            columns: 8,
            black_is_1: false,
        },
        data: Arc::new(vec![
            38, 174, 221, 132, 8, 42, 77, 82, 76, 116, 8, 37, 73, 192, 4, 0, 64,
        ]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: true,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    assert!(decode_image_pixels(&ccitt, 0, Bpc::Off).is_some());
    let expired = web_time::Instant::now() - Duration::from_millis(1);
    for image in [&jpx, &jbig, &ccitt] {
        assert!(
            with_render_deadline(Some(expired), || decode_image_pixels(image, 0, Bpc::Off))
                .is_none()
        );
    }
}

#[test]
fn staged_bands_match_full_sequential_multiscan() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = sequential_multiscan_jpeg(45, 37, &rgb420);
    let (full, fw, fh, ff) = decode_full(&data);
    for band_rows in [4u16, 16] {
        let (staged, sw, sh, sf, bands) = decode_staged(&data, band_rows, None);
        assert_eq!((sw, sh, sf), (fw, fh, ff));
        assert_bands_cover(&bands, fh);
        assert_eq!(staged, full, "band_rows={band_rows}");
    }
    let gray = [ComponentSpec { id: 1, h: 1, v: 1 }];
    let data = sequential_multiscan_jpeg(61, 47, &gray);
    let (full, fw, fh, ff) = decode_full(&data);
    let (staged, sw, sh, sf, bands) = decode_staged(&data, 7, None);
    assert_eq!((sw, sh, sf), (fw, fh, ff));
    assert_bands_cover(&bands, fh);
    assert_eq!(staged, full);
}

#[test]
fn staged_bands_match_full_baseline_rgb_420_odd_dimensions() {
    let components = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(45, 37, &components);
    let (full, fw, fh, ff) = decode_full(&data);
    for band_rows in [1u16, 5, 16, 64] {
        let (staged, sw, sh, sf, bands) = decode_staged(&data, band_rows, None);
        assert_eq!((sw, sh, sf), (fw, fh, ff));
        assert_bands_cover(&bands, fh);
        assert_eq!(staged, full, "band_rows={band_rows}");
    }
}

#[test]
fn staged_bands_match_full_gray_and_progressive() {
    let gray = [ComponentSpec { id: 1, h: 1, v: 1 }];
    for data in [
        baseline_jpeg(61, 47, &gray),
        progressive_jpeg(61, 47, &gray),
    ] {
        let (full, fw, fh, ff) = decode_full(&data);
        let (staged, sw, sh, sf, bands) = decode_staged(&data, 7, None);
        assert_eq!((sw, sh, sf), (fw, fh, ff));
        assert_bands_cover(&bands, fh);
        assert_eq!(staged, full);
    }

    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    for data in [
        baseline_jpeg(45, 37, &rgb420),
        progressive_jpeg(45, 37, &rgb420),
        baseline_jpeg(16, 16, &rgb420),
        progressive_jpeg(16, 16, &rgb420),
    ] {
        let (full, fw, fh, ff) = decode_full(&data);
        for band_rows in [3u16, 16] {
            let (staged, sw, sh, sf, bands) = decode_staged(&data, band_rows, None);
            assert_eq!((sw, sh, sf), (fw, fh, ff));
            assert_bands_cover(&bands, fh);
            assert_eq!(staged, full, "band_rows={band_rows}");
        }
    }
}

#[test]
fn staged_scaled_bands_match_full_scaled_decode() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    for data in [
        baseline_jpeg(45, 37, &rgb420),
        progressive_jpeg(45, 37, &rgb420),
    ] {
        for requested in [(16u16, 16u16), (8, 8)] {
            let mut full_decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&data));
            full_decoder.scale(requested.0, requested.1).expect("scale");
            let full = full_decoder.decode().expect("full scaled");
            let info = full_decoder.info().expect("info");
            let (staged, sw, sh, sf, bands) = decode_staged(&data, 5, Some(requested));
            assert_eq!((sw, sh, sf), (info.width, info.height, info.pixel_format));
            assert_bands_cover(&bands, sh);
            assert_eq!(staged, full);
        }
    }
}

#[test]
fn staged_band_sink_cancellation_aborts_with_cancelled() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(45, 37, &rgb420);
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&data));
    let error = decoder
        .decode_with_bands(8, |_band| false)
        .expect_err("sink cancellation");
    assert!(matches!(error, jpeg_decoder::Error::Cancelled));
}

#[test]
fn cancel_callback_aborts_a_large_jpeg_scan_promptly() {
    let gray = [ComponentSpec { id: 1, h: 1, v: 1 }];
    let data = baseline_jpeg(4000, 3000, &gray);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = calls.clone();
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&data));
    decoder.set_cancel_callback(move || {
        seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    });
    let error = decoder.decode().expect_err("cancelled");
    assert!(matches!(error, jpeg_decoder::Error::Cancelled));
    assert!(calls.load(std::sync::atomic::Ordering::Relaxed) <= 64);
}

#[test]
fn render_deadline_aborts_large_dct_decode() {
    let gray = [ComponentSpec { id: 1, h: 1, v: 1 }];
    let data = baseline_jpeg(4000, 3000, &gray);
    let image = ImageData {
        lab: false,
        width: 4000,
        height: 3000,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Dct,
        data: Arc::new(data),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let full_start = web_time::Instant::now();
    let full = decode_image_pixels(&image, 0, Bpc::Off).expect("full decode");
    let full_duration = full_start.elapsed();
    assert_eq!((full.0, full.1), (4000, 3000));
    assert_eq!(full.2.len(), 4000 * 3000 * 4);
    let deadline = web_time::Instant::now() + Duration::from_millis(1);
    let start = web_time::Instant::now();
    let cancelled =
        with_render_deadline(Some(deadline), || decode_image_pixels(&image, 0, Bpc::Off));
    let cancelled_duration = start.elapsed();
    assert!(cancelled.is_none());
    assert!(
        cancelled_duration * 2 < full_duration.max(Duration::from_millis(2)),
        "cancelled decode took {cancelled_duration:?}, full decode {full_duration:?}"
    );
}

#[test]
fn render_deadline_aborts_large_progressive_dct_decode() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = progressive_jpeg(1280, 960, &rgb420);
    let image = ImageData {
        lab: false,
        width: 1280,
        height: 960,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Dct,
        data: Arc::new(data),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let deadline = web_time::Instant::now() + Duration::from_millis(1);
    let cancelled =
        with_render_deadline(Some(deadline), || decode_image_pixels(&image, 0, Bpc::Off));
    assert!(cancelled.is_none());
}

#[test]
fn thumbnail_scale_cap_path_is_unchanged_for_staged_images() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(2048, 1536, &rgb420);
    let mut reference = jpeg_decoder::Decoder::new(std::io::Cursor::new(&data));
    reference.scale(64, 64).expect("scale");
    let pixels = reference.decode().expect("decode scaled");
    let info = reference.info().expect("info");
    let mut expected_rgba = Vec::with_capacity(pixels.len() / 3 * 4);
    for pixel in pixels.chunks_exact(3) {
        expected_rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
    }
    let image = ImageData {
        lab: false,
        width: 2048,
        height: 1536,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Dct,
        data: Arc::new(data),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (width, height, rgba) =
        with_image_decode_cap(Some(64), || decode_image_pixels(&image, 0, Bpc::Off))
            .expect("capped decode");
    assert_eq!(
        (width, height),
        (u32::from(info.width), u32::from(info.height))
    );
    assert_eq!(rgba, expected_rgba);
}

#[test]
fn render_deadline_aborts_capped_dct_decode() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(1600, 1200, &rgb420);
    let image = dct_image(data, 1600, 1200, ImageColorSpace::Rgb);
    let deadline = web_time::Instant::now() - Duration::from_millis(1);
    let cancelled = with_render_deadline(Some(deadline), || {
        with_image_decode_cap(Some(512), || decode_image_pixels(&image, 0, Bpc::Off))
    });
    assert!(cancelled.is_none());
}

#[test]
fn decode_cap_selects_bounded_idct_scale_on_small_images() {
    let rgb444 = [
        ComponentSpec { id: 1, h: 1, v: 1 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(101, 77, &rgb444);
    let image = dct_image(data.clone(), 101, 77, ImageColorSpace::Rgb);
    let cases = [
        (
            Some(64u32),
            51u32,
            39u32,
            Some(jpeg_decoder::DecodeScale::Half),
        ),
        (Some(51), 51, 39, Some(jpeg_decoder::DecodeScale::Half)),
        (Some(50), 26, 20, Some(jpeg_decoder::DecodeScale::Quarter)),
        (Some(33), 26, 20, Some(jpeg_decoder::DecodeScale::Quarter)),
        (Some(13), 13, 10, Some(jpeg_decoder::DecodeScale::Eighth)),
        // Coarsest 1/8 still exceeds 12; the decoder returns 1/8 and the
        // public raw-pixel path exposes it for the caller to resample.
        (Some(12), 13, 10, Some(jpeg_decoder::DecodeScale::Eighth)),
        (Some(101), 101, 77, None),
        (Some(200), 101, 77, None),
        (None, 101, 77, None),
    ];
    for (cap, expected_w, expected_h, scale) in cases {
        let (width, height, rgba) =
            with_image_decode_cap(cap, || decode_image_pixels(&image, 0, Bpc::Off))
                .expect("capped decode");
        assert_eq!((width, height), (expected_w, expected_h), "cap={cap:?}");
        assert_eq!(rgba.len(), expected_w as usize * expected_h as usize * 4);
        let (ref_w, ref_h, expected_rgba) = reference_rgba(&data, scale);
        assert_eq!((ref_w, ref_h), (expected_w, expected_h));
        assert_eq!(rgba, expected_rgba, "cap={cap:?}");
    }
}

#[test]
fn decode_cap_selects_bounded_idct_scale_on_staged_images() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(1600, 1200, &rgb420);
    let image = dct_image(data.clone(), 1600, 1200, ImageColorSpace::Rgb);
    for (cap, expected_w, expected_h, scale) in [
        (
            Some(1024u32),
            800u32,
            600u32,
            Some(jpeg_decoder::DecodeScale::Half),
        ),
        (
            Some(512),
            400,
            300,
            Some(jpeg_decoder::DecodeScale::Quarter),
        ),
        (Some(200), 200, 150, Some(jpeg_decoder::DecodeScale::Eighth)),
        (
            // Even 1/8 (200x150) exceeds a 150 cap; decode_image_pixels
            // returns that bounded decoder result and decode_image's cap
            // post-pass box-downsamples it to the final destination cap.
            Some(150),
            200,
            150,
            Some(jpeg_decoder::DecodeScale::Eighth),
        ),
    ] {
        let (width, height, rgba) =
            with_image_decode_cap(cap, || decode_image_pixels(&image, 0, Bpc::Off))
                .expect("capped staged decode");
        assert_eq!((width, height), (expected_w, expected_h), "cap={cap:?}");
        assert!(
            cap == Some(150) || width.max(height) <= cap.unwrap(),
            "cap={cap:?}"
        );
        assert_eq!(rgba.len(), expected_w as usize * expected_h as usize * 4);
        let (ref_w, ref_h, expected_rgba) = reference_rgba(&data, scale);
        assert_eq!((ref_w, ref_h), (expected_w, expected_h));
        assert_eq!(rgba, expected_rgba, "cap={cap:?}");
        assert!(
            rgba.len() < 1600 * 1200 * 4,
            "capped RGBA buffer must be smaller than full resolution"
        );
    }
}

#[test]
fn decode_cap_handles_gray_and_cmyk_scaled_paths() {
    let gray = [ComponentSpec { id: 1, h: 1, v: 1 }];
    let data = baseline_jpeg(101, 77, &gray);
    let image = dct_image(data.clone(), 101, 77, ImageColorSpace::Gray);
    let (width, height, rgba) =
        with_image_decode_cap(Some(33), || decode_image_pixels(&image, 0, Bpc::Off))
            .expect("capped gray decode");
    assert_eq!((width, height), (26, 20));
    let (_, _, expected) = reference_rgba(&data, Some(jpeg_decoder::DecodeScale::Quarter));
    assert_eq!(rgba, expected);
    assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));

    let cmyk = [
        ComponentSpec { id: 1, h: 1, v: 1 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
        ComponentSpec { id: 4, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(101, 77, &cmyk);
    let image = dct_image(data.clone(), 101, 77, ImageColorSpace::Cmyk);
    let (width, height, rgba) =
        with_image_decode_cap(Some(33), || decode_image_pixels(&image, 0, Bpc::Off))
            .expect("capped cmyk decode");
    assert_eq!((width, height), (26, 20));
    assert_eq!(rgba.len(), 26 * 20 * 4);
    assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
    let mut full_image = image.clone();
    full_image.data = Arc::new(data);
    let (full_w, full_h, full_rgba) =
        decode_image_pixels(&full_image, 0, Bpc::Off).expect("full cmyk decode");
    assert_eq!((full_w, full_h), (101, 77));
    assert_ne!(rgba.len(), full_rgba.len());
}

#[test]
fn sixteen_bit_lossless_grayscale_jpeg_decodes_to_gray_rgba() {
    let data = vec![
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 0x10, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11,
        0x00, 0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x08,
        0x01, 0x01, 0x00, 0x01, 0x00, 0x00, 0x7F, 0xFF, 0xD9,
    ];
    let image = dct_image(data, 1, 1, ImageColorSpace::Gray);
    let (width, height, rgba) =
        decode_image_pixels(&image, 0, Bpc::Off).expect("16-bit lossless gray JPEG");
    assert_eq!((width, height), (1, 1));
    assert_eq!(rgba, vec![128, 128, 128, 255]);
}

#[test]
fn sixteen_bit_lossless_rgb_jpeg_decodes_to_rgb_rgba() {
    let data = vec![
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x11, 0x10, 0x00, 0x01, 0x00, 0x01, 0x03, 0x01, 0x11,
        0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x01,
        0x00, 0x00, 0x1F, 0xFF, 0xD9,
    ];
    let image = dct_image(data, 1, 1, ImageColorSpace::Rgb);
    let (width, height, rgba) =
        decode_image_pixels(&image, 0, Bpc::Off).expect("16-bit lossless RGB JPEG");
    assert_eq!((width, height), (1, 1));
    assert_eq!(rgba, vec![128, 128, 128, 255]);
}

#[test]
fn sixteen_bit_lossless_cmyk_jpeg_decodes_through_cmyk_conversion() {
    let data = vec![
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x14, 0x10, 0x00, 0x01, 0x00, 0x01, 0x04, 0x01, 0x11,
        0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0x04, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x14,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x0E, 0x04, 0x01, 0x00, 0x02,
        0x00, 0x03, 0x00, 0x04, 0x00, 0x01, 0x00, 0x00, 0x0F, 0xFF, 0xD9,
    ];
    let image = dct_image(data, 1, 1, ImageColorSpace::Cmyk);
    let (width, height, rgba) =
        decode_image_pixels(&image, 0, Bpc::Off).expect("16-bit lossless CMYK JPEG");
    assert_eq!((width, height), (1, 1));
    assert_eq!(rgba, vec![82, 74, 71, 255]);
}

#[test]
fn uncapped_dct_decode_remains_byte_identical_for_staged_images() {
    let rgb420 = [
        ComponentSpec { id: 1, h: 2, v: 2 },
        ComponentSpec { id: 2, h: 1, v: 1 },
        ComponentSpec { id: 3, h: 1, v: 1 },
    ];
    let data = baseline_jpeg(1200, 1000, &rgb420);
    let image = dct_image(data.clone(), 1200, 1000, ImageColorSpace::Rgb);
    let (width, height, rgba) =
        decode_image_pixels(&image, 0, Bpc::Off).expect("uncapped staged decode");
    assert_eq!((width, height), (1200, 1000));
    let (ref_w, ref_h, expected) = reference_rgba(&data, None);
    assert_eq!((ref_w, ref_h), (1200, 1000));
    assert_eq!(rgba, expected);
}
