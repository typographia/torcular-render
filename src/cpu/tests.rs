#[test]
fn oversized_images_are_counted_instead_of_silently_dropped() {
    reset_render_diagnostics();
    assert!(!image_decode_over_budget(1024, 1024));
    assert_eq!(oversized_image_skips(), 0);
    assert!(image_decode_over_budget(IMAGE_DECODE_BUDGET_BYTES + 1, 1));
    assert!(image_decode_over_budget(1, IMAGE_DECODE_MAX_PIXELS + 1));
    assert_eq!(oversized_image_skips(), 2);
    reset_render_diagnostics();
    assert_eq!(oversized_image_skips(), 0);
}

use super::*;
use crate::{PathSegment, StrokeStyle};
use std::sync::Arc;
use torcular_layout::{Point, Rect};
/// Shorthand for the explicit BPC flags used throughout these tests.
const OFF: Bpc = Bpc::Off;
const ON: Bpc = Bpc::On;

/// A JPX image with no /ColorSpace takes its space from the codestream's
/// embedded colr profile and its pixels from that same profile.
#[test]
fn jpx_cmyk_colr_profile_decodes_through_the_profile() {
    let bytes = include_bytes!("../../tests/fixtures/embedded-icc-cmyk.jp2");
    // No image dictionary colour space: the codestream is the only source.
    assert_eq!(
        crate::jpx_color_space(bytes),
        Some(crate::ImageColorSpace::Cmyk)
    );
    let icc = crate::embedded_icc(&ImageFilter::Jpx, bytes).expect("embedded cmyk profile");
    let image = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 8,
        color_space: crate::ImageColorSpace::Cmyk,
        filter: ImageFilter::Jpx,
        data: Arc::new(bytes.to_vec()),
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
        icc: Some(icc),
        interpolate: false,
    };
    let (width, height, rgba) = decode_jpx_image_rgba(&image, 0, OFF).expect("decode jpx cmyk");
    assert_eq!((width, height), (8, 8));
    let Some(crate::IccProfile::Cmyk(profile)) = image.icc.as_deref() else {
        panic!("expected a CMYK profile on the image");
    };

    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(bytes, &settings).expect("hayro image");
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).expect("hayro decode");
    let samples = decoded.data_u8();
    assert_eq!(samples.len(), 8 * 8 * 4);
    for (index, sample) in samples.chunks_exact(4).enumerate() {
        let expected =
            profile.apply_with_policy([sample[0], sample[1], sample[2], sample[3]], 0, OFF);
        let pixel = &rgba[index * 4..index * 4 + 4];
        assert_eq!(&pixel[..3], &expected, "pixel {index}");
        assert_eq!(pixel[3], 255);
    }
}

/// A 16-bit Gray JPX with its own ICC profile must reach the profile as
/// f32 fractions. The codestream, not /BitsPerComponent, decides the
/// precision (ISO 32000-1 Table 89 leaves both optional for JPX).
#[test]
fn jpx_decode_honors_thread_local_cancel_callback() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-rgb.jp2");
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let image = hayro_jpeg2000::Image::new(bytes, &settings).expect("hayro image");
    hayro_jpeg2000::set_cancel_callback(Some(Box::new(|| true)));
    let mut context = hayro_jpeg2000::DecoderContext::default();
    assert!(image.decode(&mut context).is_err(), "cancelled decode must fail");
    hayro_jpeg2000::set_cancel_callback(None);
    let mut context = hayro_jpeg2000::DecoderContext::default();
    assert!(image.decode(&mut context).is_ok(), "callback must be cleared");
}

#[test]
fn jpx_sixteen_bit_gray_samples_use_the_profile_before_quantising() {
    let bytes = include_bytes!("../../tests/fixtures/embedded-icc-16bit-gray.jp2");
    assert_eq!(
        crate::jpx_color_space(bytes),
        Some(crate::ImageColorSpace::Gray)
    );
    let icc = crate::embedded_icc(&ImageFilter::Jpx, bytes).expect("embedded gray profile");
    assert!(matches!(icc.as_ref(), crate::IccProfile::Gray(_)));
    let image = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 16,
        color_space: crate::ImageColorSpace::Gray,
        filter: ImageFilter::Jpx,
        data: Arc::new(bytes.to_vec()),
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
        icc: Some(icc),
        interpolate: false,
    };

    let Some(crate::IccProfile::Gray(profile)) = image.icc.as_deref() else {
        unreachable!();
    };
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(bytes, &settings).expect("hayro image");
    assert_eq!(jpx.original_bit_depth(), 16);
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).expect("hayro decode");
    let wide = decoded.data_u16();
    let narrow = decoded.data_u8();
    assert_eq!(wide.len(), 64);
    assert_eq!(narrow.len(), 64);
    // The fixture is a 16-bit ramp: values a byte-oriented encoder could
    // not represent.
    for (index, &sample) in wide.iter().enumerate() {
        assert_eq!(sample, (index as u32 * 1039).min(65535) as u16);
    }

    let (width, height, rgba) = decode_jpx_image_rgba(&image, 0, OFF).expect("decode jpx gray 16");
    assert_eq!((width, height), (8, 8));
    assert_eq!(rgba.len(), 64 * 4);
    let mut differs_from_eight_bit = false;
    for (index, (&sample, &quantised)) in wide.iter().zip(&narrow).enumerate() {
        let expected = profile.apply_f32(f32::from(sample) / 65535.0);
        let pixel = &rgba[index * 4..index * 4 + 4];
        assert_eq!(&pixel[..3], &expected, "pixel {index}");
        assert_eq!(pixel[3], 255);
        // What the old path produced: quantise to 8 bits, then transform.
        let old = profile.apply(quantised);
        if old != expected {
            differs_from_eight_bit = true;
        }
    }
    assert!(
        differs_from_eight_bit,
        "the fixture must expose the 16-bit path"
    );
}

/// The CMYK variant: four 16-bit components go through the profile grid as
/// f32 fractions, so rounding to 8 bits first would change the result.
#[test]
fn jpx_sixteen_bit_cmyk_samples_use_the_profile_before_quantising() {
    let bytes = include_bytes!("../../tests/fixtures/embedded-icc-16bit-cmyk.jp2");
    assert_eq!(
        crate::jpx_color_space(bytes),
        Some(crate::ImageColorSpace::Cmyk)
    );
    let icc = crate::embedded_icc(&ImageFilter::Jpx, bytes).expect("embedded cmyk profile");
    assert!(matches!(icc.as_ref(), crate::IccProfile::Cmyk(_)));
    let image = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 16,
        color_space: crate::ImageColorSpace::Cmyk,
        filter: ImageFilter::Jpx,
        data: Arc::new(bytes.to_vec()),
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
        icc: Some(icc),
        interpolate: false,
    };

    let Some(crate::IccProfile::Cmyk(profile)) = image.icc.as_deref() else {
        unreachable!();
    };
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(bytes, &settings).expect("hayro image");
    assert_eq!(jpx.original_bit_depth(), 16);
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).expect("hayro decode");
    let wide = decoded.data_u16();
    let narrow = decoded.data_u8();
    assert_eq!(wide.len(), 64 * 4);
    assert_eq!(narrow.len(), 64 * 4);
    // The fixture stores the 16-bit C/M/Y/K planes; a wrong component
    // order or an 8-bit round trip would show up here.
    for (index, pixel) in wide.chunks_exact(4).enumerate() {
        let (x, y) = (index % 8, index / 8);
        assert_eq!(
            pixel,
            [
                (x * 8000) as u16,
                (y * 8000) as u16,
                ((x + y) * 4000) as u16,
                1000
            ]
        );
    }

    let (width, height, rgba) = decode_jpx_image_rgba(&image, 0, OFF).expect("decode jpx cmyk 16");
    assert_eq!((width, height), (8, 8));
    let mut differs_from_eight_bit = false;
    for (index, (samples, quantised)) in
        wide.chunks_exact(4).zip(narrow.chunks_exact(4)).enumerate()
    {
        let fractions = [
            f32::from(samples[0]) / 65535.0,
            f32::from(samples[1]) / 65535.0,
            f32::from(samples[2]) / 65535.0,
            f32::from(samples[3]) / 65535.0,
        ];
        let expected = profile.apply_f32_with_policy(&fractions, 0, OFF);
        let pixel = &rgba[index * 4..index * 4 + 4];
        assert_eq!(&pixel[..3], &expected, "pixel {index}");
        assert_eq!(pixel[3], 255);
        let old = profile.apply_with_policy(
            [quantised[0], quantised[1], quantised[2], quantised[3]],
            0,
            OFF,
        );
        if old != expected {
            differs_from_eight_bit = true;
        }
    }
    assert!(
        differs_from_eight_bit,
        "the fixture must expose the 16-bit path"
    );
}

// ---- 16-bit JPX: RGB, Lab and the CMYK ink pass -----------------------
//
// The fixtures are 32x32 lossless codestreams written by OpenJPEG 2.5.4
// (opj_compress is not installed on this host, so libopenjp2 was driven
// directly): jpx-rgb16.jp2 has no colour box, jpx-rgb16-icc.jp2 embeds
// the A98 matrix/TRC profile in its colr box, and jpx-cmyk16.jp2 is a
// four-component CMYK codestream.

fn jpx_test_image(
    bytes: &'static [u8],
    width: u32,
    height: u32,
    color_space: crate::ImageColorSpace,
    lab: bool,
    icc: Option<Arc<crate::IccProfile>>,
) -> ImageData {
    ImageData {
        lab,
        width,
        height,
        bits_per_component: 16,
        color_space,
        filter: ImageFilter::Jpx,
        data: Arc::new(bytes.to_vec()),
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
        icc,
        interpolate: false,
    }
}

fn jpx_samples(bytes: &[u8]) -> (Vec<u16>, Vec<u8>) {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(bytes, &settings).expect("hayro image");
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).expect("hayro decode");
    (decoded.data_u16(), decoded.data_u8())
}

fn byte_of(fraction: f32) -> u8 {
    (fraction * 255.0).round().clamp(0.0, 255.0) as u8
}

/// A 3-channel device RGB codestream deeper than 8 bits keeps the extra
/// bits until /Decode; quantising to 8 bits first changes the output byte.
#[test]
fn jpx_sixteen_bit_rgb_samples_keep_the_extra_bits_through_decode() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-rgb16.jp2");
    assert_eq!(
        crate::jpx_color_space(bytes),
        Some(crate::ImageColorSpace::Rgb)
    );
    let mut image = jpx_test_image(bytes, 32, 32, crate::ImageColorSpace::Rgb, false, None);
    // A ramp /Decode exposes the intermediate: applied after an 8-bit
    // round trip it reports a different byte for some samples.
    image.decode = Some(Arc::new(vec![0.1, 0.7, 0.1, 0.7, 0.1, 0.7]));
    let (wide, narrow) = jpx_samples(bytes);
    let (width, height, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode rgb16");
    assert_eq!((width, height), (32, 32));
    let mut differs = false;
    for (index, pixel) in wide.chunks_exact(3).enumerate() {
        let want = [0usize, 1, 2].map(|channel| {
            let raw = f32::from(pixel[channel]) / 65535.0;
            byte_of(0.1 + raw * 0.6)
        });
        let got = &rgba[index * 4..index * 4 + 3];
        assert_eq!(got, want, "pixel {index}");
        let old = [0usize, 1, 2].map(|channel| {
            let raw = f32::from(narrow[index * 3 + channel]) / 255.0;
            byte_of(0.1 + raw * 0.6)
        });
        if old != want {
            differs = true;
        }
    }
    assert!(differs, "the fixture must expose the f32 /Decode path");
}

/// A matrix/TRC RGB profile has no float entry point: lcms quantises the
/// input, so the decoder matches that reference - and applies the profile
/// exactly once rather than again on its own sRGB output.
#[test]
fn jpx_sixteen_bit_rgb_samples_use_a_matrix_profile_once() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-rgb16-icc.jp2");
    let icc = crate::embedded_icc(&ImageFilter::Jpx, bytes).expect("embedded rgb profile");
    assert!(matches!(
        icc.as_ref(),
        crate::IccProfile::Rgb(crate::RgbProfile::Matrix(_))
    ));
    let image = jpx_test_image(bytes, 32, 32, crate::ImageColorSpace::Rgb, false, Some(icc));
    let (wide, _) = jpx_samples(bytes);
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode rgb16 icc");
    let Some(crate::IccProfile::Rgb(crate::RgbProfile::Matrix(profile))) = image.icc.as_deref()
    else {
        unreachable!();
    };
    for (index, pixel) in wide.chunks_exact(3).enumerate() {
        let input = [
            byte_of(f32::from(pixel[0]) / 65535.0),
            byte_of(f32::from(pixel[1]) / 65535.0),
            byte_of(f32::from(pixel[2]) / 65535.0),
        ];
        assert_eq!(
            &rgba[index * 4..index * 4 + 3],
            &profile.apply(input),
            "pixel {index}"
        );
    }
}

fn fixed(value: f32) -> [u8; 4] {
    ((value * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(xyz: [f32; 3]) -> Vec<u8> {
    let mut tag = Vec::new();
    tag.extend_from_slice(b"XYZ ");
    tag.extend_from_slice(&[0u8; 4]);
    for value in xyz {
        tag.extend_from_slice(&fixed(value));
    }
    tag
}

fn mft1_rgb_tag(grid: usize, clut: &[u8]) -> Vec<u8> {
    let mut tag = Vec::new();
    tag.extend_from_slice(b"mft1");
    tag.extend_from_slice(&[0u8; 4]);
    tag.extend_from_slice(&[3, 3, grid as u8, 0]);
    for index in 0..9 {
        tag.extend_from_slice(&fixed(if index % 4 == 0 { 1.0 } else { 0.0 }));
    }
    for _ in 0..3 {
        for value in 0..=255u8 {
            tag.push(value);
        }
    }
    tag.extend_from_slice(clut);
    for _ in 0..3 {
        for value in 0..=255u8 {
            tag.push(value);
        }
    }
    tag
}

/// A v2 RGB LUT profile whose A2B0 maps the first channel to a ramp of
/// PCS L*, with a/b fixed at 0.  A2B1 is the inverse ramp so a relative
/// colorimetric conversion differs from the perceptual one.
fn rgb_lut_profile() -> Vec<u8> {
    let mut clut = Vec::new();
    let mut relative = Vec::new();
    for cell in 0..8usize {
        let level = ((cell / 4) * 255) as u8;
        clut.extend_from_slice(&[level, 128, 128]);
        relative.extend_from_slice(&[255 - level, 128, 128]);
    }
    let tags: [(&[u8; 4], Vec<u8>); 3] = [
        (b"wtpt", xyz_tag([0.9505, 1.0, 1.089])),
        (b"A2B0", mft1_rgb_tag(2, &clut)),
        (b"A2B1", mft1_rgb_tag(2, &relative)),
    ];
    let mut data = vec![0u8; 132];
    data[8..12].copy_from_slice(&0x0210_0000u32.to_be_bytes());
    data[12..16].copy_from_slice(b"mntr");
    data[16..20].copy_from_slice(b"RGB ");
    data[20..24].copy_from_slice(b"Lab ");
    data[36..40].copy_from_slice(b"acsp");
    data[128..132].copy_from_slice(&(tags.len() as u32).to_be_bytes());
    let base = 132 + tags.len() * 12;
    data.resize(base, 0);
    let mut blob = Vec::new();
    for (index, (signature, tag)) in tags.iter().enumerate() {
        let entry = 132 + index * 12;
        let offset = base + blob.len();
        data[entry..entry + 4].copy_from_slice(*signature);
        data[entry + 4..entry + 8].copy_from_slice(&(offset as u32).to_be_bytes());
        data[entry + 8..entry + 12].copy_from_slice(&(tag.len() as u32).to_be_bytes());
        blob.extend_from_slice(tag);
        while blob.len() % 4 != 0 {
            blob.push(0);
        }
    }
    data.extend_from_slice(&blob);
    let size = (data.len() as u32).to_be_bytes();
    data[0..4].copy_from_slice(&size);
    data
}

/// An RGB LUT profile samples its CLUT with the codestream's f32 input;
/// quantising to 8 bits first moves the PCS value off the profile grid.
#[test]
fn jpx_sixteen_bit_rgb_samples_use_a_lut_profile_before_quantising() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-rgb16.jp2");
    let lut = crate::cmyk_icc::RgbLutTransform::parse(&rgb_lut_profile()).expect("parse rgb lut");
    assert!(lut.has_forward());
    let image = jpx_test_image(
        bytes,
        32,
        32,
        crate::ImageColorSpace::Rgb,
        false,
        Some(Arc::new(crate::IccProfile::Rgb(crate::RgbProfile::Lut(
            lut,
        )))),
    );
    let Some(crate::IccProfile::Rgb(crate::RgbProfile::Lut(lut))) = image.icc.as_deref() else {
        unreachable!();
    };
    let (wide, _) = jpx_samples(bytes);
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode rgb16 lut");
    let mut differs = false;
    for (index, pixel) in wide.chunks_exact(3).enumerate() {
        let fractions = [
            f32::from(pixel[0]) / 65535.0,
            f32::from(pixel[1]) / 65535.0,
            f32::from(pixel[2]) / 65535.0,
        ];
        let want = lut.apply_f32_with_policy(&fractions, 0, OFF);
        assert_eq!(&rgba[index * 4..index * 4 + 3], &want, "pixel {index}");
        let quantised = fractions.map(byte_of);
        if lut.apply_with_policy(quantised, 0, OFF) != want {
            differs = true;
        }
        let wide_pcs = lut.to_pcs_f32(&fractions, 0).expect("f32 pcs");
        let narrow_pcs = lut.to_pcs(quantised, 0).expect("u8 pcs");
        if (wide_pcs[0] - narrow_pcs[0]).abs() > 0.01 {
            differs = true;
        }
    }
    assert!(differs, "the fixture must expose the f32 CLUT input path");
}

/// A 16-bit CalRGB image keeps the codestream samples until the
/// parametric shaper; the 8-bit round trip moves some output bytes.
#[test]
fn jpx_sixteen_bit_calrgb_keeps_the_samples_before_the_shaper() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-calrgb16.jp2");
    assert_eq!(
        crate::jpx_color_space(bytes),
        Some(crate::ImageColorSpace::Rgb)
    );
    let transform = crate::icc::ParametricRgb::cal_rgb([0.9505, 1.0, 1.089], [1.0, 1.0, 1.0], None)
        .expect("cal rgb");
    let image = jpx_test_image(
        bytes,
        32,
        32,
        crate::ImageColorSpace::Rgb,
        false,
        Some(Arc::new(crate::IccProfile::CalRgb(transform.clone()))),
    );
    let (wide, narrow) = jpx_samples(bytes);
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode calrgb16");
    let mut differs = false;
    for (index, pixel) in wide.chunks_exact(3).enumerate() {
        let want = transform.apply([
            f32::from(pixel[0]) / 65535.0,
            f32::from(pixel[1]) / 65535.0,
            f32::from(pixel[2]) / 65535.0,
        ]);
        let want = want.map(byte_of);
        assert_eq!(&rgba[index * 4..index * 4 + 3], &want, "pixel {index}");
        let old = transform.apply([
            f32::from(narrow[index * 3]) / 255.0,
            f32::from(narrow[index * 3 + 1]) / 255.0,
            f32::from(narrow[index * 3 + 2]) / 255.0,
        ]);
        if old.map(byte_of) != want {
            differs = true;
        }
    }
    assert!(differs, "the fixture must expose the 16-bit CalRGB path");
}

/// Lab samples at 16 bits read L/a*/b* from the codestream fractions;
/// an 8-bit round trip changes the sRGB byte for some pixels.
#[test]
fn jpx_sixteen_bit_lab_samples_keep_the_extra_bits() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-rgb16.jp2");
    let image = jpx_test_image(bytes, 32, 32, crate::ImageColorSpace::Rgb, true, None);
    let (wide, narrow) = jpx_samples(bytes);
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode lab16");
    let mut differs = false;
    for (index, pixel) in wide.chunks_exact(3).enumerate() {
        let lab = [
            f32::from(pixel[0]) / 65535.0 * 100.0,
            f32::from(pixel[1]) / 65535.0 * 255.0 - 128.0,
            f32::from(pixel[2]) / 65535.0 * 255.0 - 128.0,
        ];
        let rgb = crate::icc::lab_to_srgb(lab[0], lab[1], lab[2]);
        let want = [byte_of(rgb[0]), byte_of(rgb[1]), byte_of(rgb[2])];
        assert_eq!(&rgba[index * 4..index * 4 + 3], want, "pixel {index}");
        let old = crate::icc::lab_to_srgb(
            f32::from(narrow[index * 3]) / 255.0 * 100.0,
            f32::from(narrow[index * 3 + 1]) / 255.0 * 255.0 - 128.0,
            f32::from(narrow[index * 3 + 2]) / 255.0 * 255.0 - 128.0,
        );
        if [byte_of(old[0]), byte_of(old[1]), byte_of(old[2])] != want {
            differs = true;
        }
    }
    assert!(differs, "the fixture must expose the 16-bit Lab path");
}

/// A 16-bit CMYK codestream feeds the ink pass f32 tints.  A /Matte
/// amplifies the low bits before the pass complement, so the 8-bit view
/// reports different ink for many pixels.
#[test]
fn jpx_sixteen_bit_cmyk_ink_keeps_the_tint_before_the_pass() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-cmyk16.jp2");
    assert_eq!(
        crate::jpx_color_space(bytes),
        Some(crate::ImageColorSpace::Cmyk)
    );
    let mut image = jpx_test_image(bytes, 32, 32, crate::ImageColorSpace::Cmyk, false, None);
    image.matte = Some(Arc::new(vec![0.25, 0.25, 0.25, 0.25]));
    let mask_samples: Vec<u8> = (0..32usize)
        .flat_map(|y| (0..32usize).map(move |x| ((x * 8 + y * 3) % 256) as u8))
        .collect();
    let mut smask = jpx_test_image(bytes, 32, 32, crate::ImageColorSpace::Gray, false, None);
    smask.filter = ImageFilter::Raw;
    smask.bits_per_component = 8;
    smask.data = Arc::new(mask_samples);
    image.smask = Some(Arc::new(smask));

    let (wide, narrow) = jpx_samples(bytes);
    let cmy = decode_image_cmyk_ink(&image, InkPass::Cmy, None, 0, OFF).expect("cmy pass");
    let k = decode_image_cmyk_ink(&image, InkPass::K, None, 0, OFF).expect("k pass");
    let unmatt = |value: f32, alpha: f32| {
        if alpha <= 0.0 {
            return 0.0;
        }
        ((value - (1.0 - alpha) * 0.25) / alpha).clamp(0.0, 1.0)
    };
    let mut differs = false;
    for (index, pixel) in wide.chunks_exact(4).enumerate() {
        let (x, y) = (index % 32, index / 32);
        let alpha = f32::from(((x * 8 + y * 3) % 256) as u8) / 255.0;
        let fractions = [
            f32::from(pixel[0]) / 65535.0,
            f32::from(pixel[1]) / 65535.0,
            f32::from(pixel[2]) / 65535.0,
            f32::from(pixel[3]) / 65535.0,
        ];
        let ink =
            |channel: usize| ((1.0 - unmatt(fractions[channel], alpha)) * 255.0).round() as u8;
        for channel in 0..3 {
            assert_eq!(cmy.data()[index * 4 + channel], ink(channel), "cmy {index}");
        }
        assert_eq!(k.data()[index * 4], ink(3), "k {index}");
        let old = [
            f32::from(narrow[index * 4]) / 255.0,
            f32::from(narrow[index * 4 + 1]) / 255.0,
            f32::from(narrow[index * 4 + 2]) / 255.0,
            f32::from(narrow[index * 4 + 3]) / 255.0,
        ];
        if (0..3).any(|channel| {
            ink(channel) != ((1.0 - unmatt(old[channel], alpha)) * 255.0).round() as u8
        }) || ink(3) != ((1.0 - unmatt(old[3], alpha)) * 255.0).round() as u8
        {
            differs = true;
        }
    }
    assert!(differs, "the matte must expose the 16-bit tint");

    // The group path agrees: a device CMYK image has no source profile,
    // so the link hands the f32 tint through unchanged.
    if let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc") {
        let profile = crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse");
        let group = Arc::new(crate::IccProfile::Cmyk(profile));
        let scope = enter_ink_group(Some(&group));
        let grouped =
            decode_image_for_pass(&image, Some(InkPass::Cmy), 0, OFF).expect("group cmy pass");
        drop(scope);
        assert_eq!(grouped.data(), cmy.data());
    }
}

/// Without a /Matte, a 16-bit CMYK codestream with its own profile still
/// links into a different ink group in f32: the u8 link rounds the tints
/// before the destination B2A table and changes some ink bytes.
#[test]
fn jpx_sixteen_bit_cmyk_ink_links_through_the_pcs_in_f32() {
    let bytes = include_bytes!("../../tests/fixtures/jpx-cmyk16.jp2");
    let (Ok(source_data), Ok(dest_data)) = (
        std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/ps_cmyk.icc"),
        std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc"),
    ) else {
        return;
    };
    let source = crate::cmyk_icc::CmykIccTransform::parse(&source_data).expect("parse ps_cmyk");
    let dest = crate::cmyk_icc::CmykIccTransform::parse(&dest_data).expect("parse default_cmyk");
    if !dest.has_reverse() {
        return;
    }
    let image = jpx_test_image(
        bytes,
        32,
        32,
        crate::ImageColorSpace::Cmyk,
        false,
        Some(Arc::new(crate::IccProfile::Cmyk(source.clone()))),
    );
    let group = Arc::new(crate::IccProfile::Cmyk(dest.clone()));
    let scope = enter_ink_group(Some(&group));
    let cmy = decode_image_for_pass(&image, Some(InkPass::Cmy), 0, OFF).expect("group cmy pass");
    drop(scope);

    let (wide, narrow) = jpx_samples(bytes);
    let mut differs = false;
    for (index, pixel) in wide.chunks_exact(4).enumerate() {
        let fractions = [
            f32::from(pixel[0]) / 65535.0,
            f32::from(pixel[1]) / 65535.0,
            f32::from(pixel[2]) / 65535.0,
            f32::from(pixel[3]) / 65535.0,
        ];
        let linked = crate::cmyk_icc::CmykIccTransform::link_f32_with_policy(
            &source, &dest, &fractions, 0, OFF,
        )
        .expect("f32 link");
        let want = [0usize, 1, 2].map(|channel| ((1.0 - linked[channel]) * 255.0).round() as u8);
        assert_eq!(
            &cmy.data()[index * 4..index * 4 + 3],
            &want,
            "pixel {index}"
        );
        let quantised = [
            narrow[index * 4],
            narrow[index * 4 + 1],
            narrow[index * 4 + 2],
            narrow[index * 4 + 3],
        ];
        let old =
            crate::cmyk_icc::CmykIccTransform::link_with_policy(&source, &dest, quantised, 0, OFF)
                .expect("u8 link");
        let old = [0usize, 1, 2]
            .map(|channel| ((1.0 - f32::from(old[channel]) / 255.0) * 255.0).round() as u8);
        if old != want {
            differs = true;
        }
    }
    assert!(differs, "the f32 PCS link must keep some 16-bit tints");
}

/// 16-bit CMYK raw samples must reach the ICC profile as f32 values: the
/// 8-bit path quantises first and drifts off the profile grid.
#[test]
fn sixteen_bit_cmyk_samples_use_the_profile_before_quantising() {
    let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
    else {
        return;
    };
    let profile = crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse default_cmyk");
    let samples: [[u16; 4]; 3] = [
        [12_345, 23_456, 34_567, 45_678],
        [54_321, 43_210, 32_109, 21_098],
        [65_535, 1, 32_768, 16_384],
    ];
    let mut data16 = Vec::new();
    for pixel in samples {
        for value in pixel {
            data16.extend_from_slice(&value.to_be_bytes());
        }
    }
    let image16 = ImageData {
        lab: false,
        width: samples.len() as u32,
        height: 1,
        bits_per_component: 16,
        color_space: ImageColorSpace::Cmyk,
        filter: ImageFilter::Raw,
        data: Arc::new(data16),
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
        icc: Some(Arc::new(crate::IccProfile::Cmyk(profile.clone()))),
        interpolate: false,
    };
    let (_, _, rgba16) = decode_image_rgba(&image16, 0, OFF).expect("16-bit decode");

    // Same fractions quantised to 8 bits, the old decode path.
    let mut data8 = Vec::new();
    for pixel in samples {
        for value in pixel {
            let quantised = (f32::from(value) / 65_535.0 * 255.0).round() as u8;
            data8.push(quantised);
        }
    }
    let image8 = ImageData {
        bits_per_component: 8,
        data: Arc::new(data8),
        ..image16.clone()
    };
    let (_, _, rgba8) = decode_image_rgba(&image8, 0, OFF).expect("8-bit decode");

    let mut f32_total = 0u32;
    let mut eight_total = 0u32;
    for (index, pixel) in samples.iter().enumerate() {
        let input = pixel.map(|value| f32::from(value) / 65_535.0);
        // The decode was asked for the explicit Off policy; the default
        // would force BPC toward the v4 sRGB target for intent 0.
        let want = profile.apply_f32_with_policy(&input, 0, OFF);
        let got16 = &rgba16[index * 4..index * 4 + 3];
        let got8 = &rgba8[index * 4..index * 4 + 3];
        f32_total += (0..3)
            .map(|channel| u32::from(got16[channel].abs_diff(want[channel])))
            .sum::<u32>();
        eight_total += (0..3)
            .map(|channel| u32::from(got8[channel].abs_diff(want[channel])))
            .sum::<u32>();
    }
    assert_eq!(f32_total, 0, "16-bit samples go through the f32 PCS path");
    assert!(
        eight_total > f32_total,
        "8-bit quantisation should drift ({eight_total} vs {f32_total})"
    );
}

/// A CMYK group whose profile differs from an Indexed image's palette
/// profile links every palette tint through the PCS.
#[test]
fn an_indexed_cmyk_palette_links_into_a_different_group_profile() {
    let Ok(source_data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/ps_cmyk.icc")
    else {
        return;
    };
    let Ok(dest_data) =
        std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
    else {
        return;
    };
    let source = crate::cmyk_icc::CmykIccTransform::parse(&source_data).expect("parse ps_cmyk");
    let dest = crate::cmyk_icc::CmykIccTransform::parse(&dest_data).expect("parse default_cmyk");
    if !dest.has_reverse() {
        return;
    }
    let tints: Vec<[u8; 4]> = vec![[0, 0, 0, 0], [200, 40, 90, 10], [12, 240, 180, 60]];
    let image = ImageData {
        lab: false,
        width: tints.len() as u32,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Indexed,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 1, 2]),
        palette: None,
        cmyk_palette: Some(Arc::new(tints.clone())),
        cmyk_palette_icc: Some(Arc::new(crate::IccProfile::Cmyk(source.clone()))),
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
    let dest_profile = Arc::new(crate::IccProfile::Cmyk(dest.clone()));
    let scope = enter_ink_group(Some(&dest_profile));
    let pixmap = decode_image_cached(&image, Some(InkPass::Cmy), 0, OFF).expect("ink decode");
    drop(scope);
    for (index, tint) in tints.iter().enumerate() {
        let linked =
            crate::cmyk_icc::CmykIccTransform::link_with_policy(&source, &dest, *tint, 0, OFF)
                .expect("link through the PCS");
        let want = [
            ((1.0 - f32::from(linked[0]) / 255.0) * 255.0).round() as u8,
            ((1.0 - f32::from(linked[1]) / 255.0) * 255.0).round() as u8,
            ((1.0 - f32::from(linked[2]) / 255.0) * 255.0).round() as u8,
            255,
        ];
        let got = &pixmap.data()[index * 4..index * 4 + 4];
        assert_eq!(got, want, "palette tint {index}");
    }
}

#[test]
fn an_eight_bit_gray_image_applies_its_icc_curve_once() {
    let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_gray.icc")
    else {
        return;
    };
    let profile = crate::icc::GrayTransform::parse(&data).expect("parse default_gray");
    let image = |bits: u8, samples: Vec<u8>| ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: bits,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: std::sync::Arc::new(samples),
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
        icc: Some(std::sync::Arc::new(crate::IccProfile::Gray(
            profile.clone(),
        ))),
        interpolate: false,
    };
    let (_, _, byte) = decode_image_rgba(&image(8, vec![128]), 0, OFF).expect("8-bit");
    assert_eq!(&byte[..3], &profile.apply(128));
    // 0x8000/0xFFFF, not a byte round trip: the 16-bit path must not be
    // transformed a second time by the final gray hook.
    let (_, _, wide) = decode_image_rgba(&image(16, vec![0x80, 0x00]), 0, OFF).expect("16-bit");
    assert_eq!(&wide[..3], &profile.apply_f32(32768.0 / 65535.0));
}

#[test]
fn a_calrgb_image_applies_its_shaper() {
    let transform = crate::icc::ParametricRgb::cal_rgb([0.9505, 1.0, 1.089], [1.0, 1.0, 1.0], None)
        .expect("cal rgb");
    let image = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: std::sync::Arc::new(vec![255, 0, 0]),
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
        icc: Some(std::sync::Arc::new(crate::IccProfile::CalRgb(
            transform.clone(),
        ))),
        interpolate: false,
    };
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode");
    let want = transform.apply([1.0, 0.0, 0.0]);
    for channel in 0..3 {
        let expected = (want[channel] * 255.0).round().clamp(0.0, 255.0) as u8;
        assert_eq!(rgba[channel], expected);
    }
}

#[test]
fn a_cmyk_image_uses_its_icc_profile() {
    let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
    else {
        return;
    };
    let profile = crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse default_cmyk");
    let image = |icc: Option<Arc<crate::IccProfile>>| ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Cmyk,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 0, 0, 255]),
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
        icc,
        interpolate: false,
    };
    let (_, _, device) = decode_image_rgba(&image(None), 0, OFF).expect("device decode");
    assert_eq!(&device[..3], &crate::cmyk::to_rgb(0, 0, 0, 255));
    let cmyk = crate::IccProfile::Cmyk(profile.clone());
    let (_, _, converted) =
        decode_image_rgba(&image(Some(Arc::new(cmyk))), 0, OFF).expect("icc decode");
    // The decode was asked for the explicit Off policy; apply() would
    // instead resolve the default against the v4 sRGB target and force
    // compensation for the perceptual intent.
    assert_eq!(
        &converted[..3],
        &profile.apply_with_options([0, 0, 0, 255], 0, false)
    );
    assert_ne!(&converted[..3], &device[..3]);
}

#[test]
fn cancellation_interrupts_a_large_raw_image_decode() {
    let width = 8000usize;
    let height = 6000usize;
    let image = ImageData {
        lab: false,
        width: width as u32,
        height: height as u32,
        bits_per_component: 16,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0u8; width * height * 3 * 2]),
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
    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(1);
    let decoded = with_render_deadline(Some(deadline), || decode_image(&image, 0, Bpc::Off));
    assert!(decoded.is_none(), "decode should stop at the deadline");
}

#[test]
fn cancel_aborts_render_and_leaves_normal_path_intact() {
    use crate::{DisplayList, DrawOp};
    // Many independent one-point fill paths: the op loop runs long
    // enough for the per-op cancellation check to fire early, and no
    // single op is expensive.
    let mut ops = Vec::new();
    for index in 0..4096i64 {
        ops.push(DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(index, 0)),
                PathSegment::LineTo(Point::new(index + 1, 1)),
                PathSegment::LineTo(Point::new(index, 2)),
            ],
            bbox: Rect::new(index, 0, index + 1, 2),
            fill: Some([0.0, 0.0, 0.0, 1.0]),
            stroke: None,
            glyph: None,
            rect_aa: false,
            stroke_style: None,
            blend: crate::BlendMode::Normal,
            even_odd: false,
            width: 0.0,
        });
    }
    let list = DisplayList { ops };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 8192.0,
        height: 2.0,
        scale: 1.0,
        rotate: 0,
    };
    // Uncancelled: the render completes.
    let complete = render(&list, &viewport).expect("complete render");
    assert_eq!(complete.width(), 8192);

    // Cancelled up front: the render aborts with the cancellation
    // error instead of painting anything.
    let handle = CancelHandle::new();
    handle.cancel();
    let aborted = with_cancel_handle(handle, || render(&list, &viewport));
    assert!(matches!(aborted, Err(err) if err.is_cancelled()));
}

#[test]
fn cancel_probe_aborts_a_render_until_it_is_cleared() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    let list = DisplayList::default();
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 16.0,
        height: 16.0,
        scale: 1.0,
        rotate: 0,
    };
    let probe_flag = flag.clone();
    let completed = with_cancel_probe(
        move || probe_flag.load(Ordering::Relaxed),
        || render(&list, &viewport),
    );
    assert!(completed.is_ok());

    flag.store(true, Ordering::Relaxed);
    let probe_flag = flag.clone();
    let aborted = with_cancel_probe(
        move || probe_flag.load(Ordering::Relaxed),
        || render(&list, &viewport),
    );
    assert!(matches!(aborted, Err(error) if error.is_cancelled()));
}

#[test]
fn cancellation_interrupts_a_single_large_image_draw() {
    let (width, height) = (2048u32, 1536u32);
    let image = ImageData {
        lab: false,
        width,
        height,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![128u8; width as usize * height as usize]),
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
    let list = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 2048_000_000, 1536_000_000),
            image: Arc::new(image),
            matrix: [2048.0, 0.0, 0.0, 1536.0, 0.0, 0.0],
            tint: None,
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 2048.0,
        height: 1536.0,
        scale: 1.0,
        rotate: 0,
    };
    clear_image_cache();
    let full_start = web_time::Instant::now();
    let full = with_image_cache_disabled(|| render(&list, &viewport)).expect("full render");
    let full_duration = full_start.elapsed();
    assert_eq!((full.width(), full.height()), (width, height));
    let centre = ((height as usize / 2) * width as usize + width as usize / 2) * 4;
    assert_eq!(full.data()[centre], 128);

    clear_image_cache();
    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(1);
    let started = web_time::Instant::now();
    let aborted = with_render_deadline(Some(deadline), || render(&list, &viewport));
    let cancelled_duration = started.elapsed();
    assert!(
        aborted
            .as_ref()
            .err()
            .is_some_and(crate::RenderError::is_cancelled),
        "a cancelled image draw must report cancellation"
    );
    assert_eq!(
        image_cache_bytes(),
        0,
        "cancelled decode must not cache pixels"
    );
    assert!(
        cancelled_duration * 3 < full_duration * 2,
        "cancelled draw took {cancelled_duration:?}, full render {full_duration:?}"
    );

    clear_image_cache();
    let small = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![96]),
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
    let normal = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            image: Arc::new(small),
            matrix: [100.0, 0.0, 0.0, 100.0, 0.0, 0.0],
            tint: None,
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let recovered = render(&normal, &viewport).expect("normal render after cancellation");
    let offset = (50 * recovered.width() as usize + 50) * 4;
    assert_eq!(&recovered.data()[offset..offset + 4], &[96, 96, 96, 255]);
}

#[test]
fn cancellation_interrupts_a_large_shading_draw() {
    let list = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(0, 0, 1000_000_000, 1000_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [0.0, 500_000_000.0],
                    end: [1000_000_000.0, 500_000_000.0],
                },
                stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 1000.0,
        height: 1000.0,
        scale: 1.0,
        rotate: 0,
    };
    let full_start = web_time::Instant::now();
    let full = render(&list, &viewport).expect("full shading render");
    let full_duration = full_start.elapsed();
    assert_eq!((full.width(), full.height()), (1000, 1000));

    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(1);
    let started = web_time::Instant::now();
    let aborted = with_render_deadline(Some(deadline), || render(&list, &viewport));
    let cancelled_duration = started.elapsed();
    assert!(
        aborted
            .as_ref()
            .err()
            .is_some_and(crate::RenderError::is_cancelled),
        "a cancelled shading draw must report cancellation"
    );
    assert!(
        cancelled_duration * 3 < full_duration * 2,
        "cancelled shading took {cancelled_duration:?}, full render {full_duration:?}"
    );
}

#[test]
fn cancellation_interrupts_a_dense_tiling_pattern() {
    let cell = DisplayList {
        ops: vec![DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(0, 0)),
                PathSegment::LineTo(Point::new(4_000_000, 0)),
                PathSegment::LineTo(Point::new(4_000_000, 4_000_000)),
                PathSegment::LineTo(Point::new(0, 4_000_000)),
                PathSegment::Close,
            ],
            bbox: Rect::new(0, 0, 4_000_000, 4_000_000),
            fill: Some([1.0, 0.0, 0.0, 1.0]),
            stroke: None,
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }],
    };
    let pattern = crate::TilingPatternData {
        cell: Arc::new(cell),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bbox: [0.0, 0.0, 4.0, 4.0],
        x_step: 4.0,
        y_step: 4.0,
        colored: true,
    };
    let list = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(0, 0, 360_000_000, 360_000_000),
            pattern: Arc::new(pattern),
            tint: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 360.0,
        height: 360.0,
        scale: 1.0,
        rotate: 0,
    };
    let full_start = web_time::Instant::now();
    let full = render(&list, &viewport).expect("full tiling render");
    let full_duration = full_start.elapsed();
    let offset = (2 * full.width() as usize + 2) * 4;
    assert_eq!(&full.data()[offset..offset + 4], &[255, 0, 0, 255]);

    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(1);
    let started = web_time::Instant::now();
    let aborted = with_render_deadline(Some(deadline), || render(&list, &viewport));
    let cancelled_duration = started.elapsed();
    assert!(
        aborted
            .as_ref()
            .err()
            .is_some_and(crate::RenderError::is_cancelled),
        "a cancelled tiling draw must report cancellation"
    );
    assert!(
        cancelled_duration * 3 < full_duration * 2,
        "cancelled tiling took {cancelled_duration:?}, full render {full_duration:?}"
    );
}

#[test]
fn a_clipped_tiling_pattern_keeps_its_placement_and_mask() {
    let pattern = crate::TilingPatternData {
        cell: Arc::new(tiling_cell_list([1.0, 0.0, 0.0, 1.0])),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bbox: [0.0, 0.0, 10.0, 10.0],
        x_step: 10.0,
        y_step: 10.0,
        colored: true,
    };
    let clipped = DrawOp::Clip {
        bbox: Rect::new(10_000_000, 20_000_000, 60_000_000, 80_000_000),
        segments: Vec::new().into(),
        even_odd: false,
        stroke: None,
        ops: vec![
            DrawOp::TilingPattern {
                bbox: Rect::new(10_000_000, 20_000_000, 60_000_000, 80_000_000),
                pattern: Arc::new(pattern.clone()),
                tint: None,
                alpha: 1.0,
                blend: crate::BlendMode::Normal,
            },
            DrawOp::TilingPattern {
                bbox: Rect::new(10_000_000, 20_000_000, 60_000_000, 80_000_000),
                pattern: Arc::new(pattern),
                tint: None,
                alpha: 1.0,
                blend: crate::BlendMode::Normal,
            },
        ],
    };
    let list = DisplayList { ops: vec![clipped] };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).expect("clipped tiling render");
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    // Page (12, 25) maps to device (12, 75): inside the clip and the
    // red left half of the tile.  The transparent right half and the
    // area outside the clip stay white paper.
    assert_eq!(pixel(12, 75), vec![255, 0, 0, 255]);
    assert_eq!(pixel(17, 75), vec![255, 255, 255, 255]);
    assert_eq!(pixel(5, 75), vec![255, 255, 255, 255]);
}
#[test]
fn cancellation_interrupts_a_huge_path_build() {
    let mut segments = Vec::with_capacity(600_000);
    for index in 0..600_000i64 {
        segments.push(PathSegment::MoveTo(Point::new(
            (index % 100) * 1_000_000,
            (index % 97) * 1_000_000,
        )));
    }
    let list = DisplayList {
        ops: vec![DrawOp::Path {
            segments,
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            fill: Some([1.0, 0.0, 0.0, 1.0]),
            stroke: None,
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let full_start = web_time::Instant::now();
    render(&list, &viewport).expect("full path render");
    let full_duration = full_start.elapsed();

    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(1);
    let started = web_time::Instant::now();
    let aborted = with_render_deadline(Some(deadline), || render(&list, &viewport));
    let cancelled_duration = started.elapsed();
    assert!(
        aborted
            .as_ref()
            .err()
            .is_some_and(crate::RenderError::is_cancelled),
        "a cancelled path build must report cancellation"
    );
    assert!(
        cancelled_duration * 3 < full_duration * 2,
        "cancelled path took {cancelled_duration:?}, full render {full_duration:?}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_render_propagates_cancel_and_deadline() {
    use crate::{render_parallel, with_cancel_handle, CancelHandle};
    let list = DisplayList {
        ops: vec![page_rect([0.2, 0.4, 0.6, 1.0], crate::BlendMode::Normal)],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 200.0,
        height: 200.0,
        scale: 1.0,
        rotate: 0,
    };
    let ok = render_parallel(&list, &viewport, 4).expect("parallel render");
    assert_eq!((ok.width(), ok.height()), (200, 200));

    let handle = CancelHandle::new();
    handle.cancel();
    let aborted = with_cancel_handle(handle, || render_parallel(&list, &viewport, 4));
    assert!(matches!(aborted, Err(err) if err.is_cancelled()));

    let deadline = web_time::Instant::now() - std::time::Duration::from_millis(1);
    let aborted = with_render_deadline(Some(deadline), || render_parallel(&list, &viewport, 4));
    assert!(matches!(aborted, Err(err) if err.is_cancelled()));

    let large = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(0, 0, 1600_000_000, 1600_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [0.0, 800_000_000.0],
                    end: [1600_000_000.0, 800_000_000.0],
                },
                stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 1600.0,
        height: 1600.0,
        scale: 1.0,
        rotate: 0,
    };
    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(1);
    let aborted = with_render_deadline(Some(deadline), || render_parallel(&large, &viewport, 4));
    assert!(matches!(aborted, Err(err) if err.is_cancelled()));
}
#[test]
fn rotated_viewport_swaps_pixel_dimensions() {
    let page = PageBox {
        rotate: 90,
        ..PageBox::default()
    };
    let viewport = Viewport::from_page_box(&page, 72.0);
    assert_eq!(viewport.pixel_width(), 792);
    assert_eq!(viewport.pixel_height(), 612);
}

#[test]
fn viewport_transform_fills_the_requested_bitmap() {
    // A fractional page box is mapped onto the *integer* bitmap the
    // caller asked for (pdfium's GetDisplayMatrixForRect): the scale is
    // 596/595.276 by 842/841.89, not 1.0.
    let crop = crate::Rect::new(0, 0, 595_276_000, 841_890_000);
    let page = PageBox {
        media: crop,
        crop,
        rotate: 0,
        user_unit_micro: 1_000_000,
    };
    let viewport = Viewport::from_page_box(&page, 72.0);
    assert_eq!(
        (viewport.pixel_width(), viewport.pixel_height()),
        (596, 842)
    );
    let t = skia_transform(viewport.transform());
    let mut bottom_left = tiny_skia::Point::from_xy(0.0, 0.0);
    t.map_point(&mut bottom_left);
    assert!((bottom_left.x - 0.0).abs() < 1e-3, "{bottom_left:?}");
    assert!((bottom_left.y - 842.0).abs() < 1e-3, "{bottom_left:?}");
    let mut top_right = tiny_skia::Point::from_xy(595.276, 841.89);
    t.map_point(&mut top_right);
    assert!((top_right.x - 596.0).abs() < 1e-3, "{top_right:?}");
    assert!((top_right.y - 0.0).abs() < 1e-3, "{top_right:?}");
}

#[test]
fn an_undecodable_image_paints_nothing() {
    let image = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Dct,
        data: Arc::new(b"not a jpeg".to_vec()),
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
    let list = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            image: Arc::new(image),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            tint: None,
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    // The page starts white; a failed decode adds no grey placeholder.
    assert!(pixmap
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| *pixel == [255, 255, 255, 255]));
}

/// A path holding only a moveto has no geometry. PDF 32000-1 8.5.3.1
/// paints nothing and pdfium skips the op; the page still renders.
#[test]
fn a_moveto_only_path_paints_nothing() {
    let list = DisplayList {
        ops: vec![DrawOp::Path {
            segments: vec![PathSegment::MoveTo(Point::new(10_000_000, 10_000_000))],
            bbox: Rect::new(10_000_000, 10_000_000, 10_000_000, 10_000_000),
            fill: Some([0.0, 0.0, 0.0, 1.0]),
            stroke: Some(Box::new([0.0, 0.0, 0.0, 1.0])),
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    assert!(pixmap
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| *pixel == [255, 255, 255, 255]));
}

/// pdfium turns a path that moves to a point and immediately closes it
/// into a zero-length closed segment for round line caps, which paints a
/// dot (cpdf_streamcontentparser.cpp, AddPathObjectFromPoints). Butt and
/// square caps leave it unpainted.
#[test]
fn a_closed_move_with_round_cap_paints_a_dot() {
    let path_op = |cap| DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(Point::new(50_000_000, 50_000_000)),
            PathSegment::Close,
        ],
        bbox: Rect::new(50_000_000, 50_000_000, 50_000_000, 50_000_000),
        fill: None,
        stroke: Some(Box::new([0.0, 0.0, 0.0, 1.0])),
        width: 4.0,
        stroke_style: Some(Arc::new(StrokeStyle {
            cap,
            ..StrokeStyle::default()
        })),
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: crate::BlendMode::Normal,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let dot = render(
        &DisplayList {
            ops: vec![path_op(crate::StrokeCap::Round)],
        },
        &viewport,
    )
    .unwrap();
    assert!(
        dot.data()
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| *pixel != [255, 255, 255, 255]),
        "round cap should paint the degenerate closed path"
    );
    let butt = render(
        &DisplayList {
            ops: vec![path_op(crate::StrokeCap::Butt)],
        },
        &viewport,
    )
    .unwrap();
    assert!(butt
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| *pixel == [255, 255, 255, 255]));
}

/// A tile carries exactly the full-page pixels at that offset, so a
/// large page can be produced tile by tile without a full-page buffer.
#[test]
fn a_tile_matches_the_same_region_of_the_full_render() {
    let list = DisplayList {
        ops: vec![
            DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(5_000_000, 5_000_000)),
                    PathSegment::LineTo(Point::new(45_000_000, 5_000_000)),
                    PathSegment::LineTo(Point::new(45_000_000, 45_000_000)),
                    PathSegment::Close,
                ],
                bbox: Rect::new(5_000_000, 5_000_000, 45_000_000, 45_000_000),
                fill: Some([0.8, 0.1, 0.1, 1.0]),
                stroke: None,
                width: 0.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            },
            DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(20_000_000, 20_000_000)),
                    PathSegment::CubicTo {
                        control1: Point::new(40_000_000, 20_000_000),
                        control2: Point::new(40_000_000, 40_000_000),
                        to: Point::new(20_000_000, 40_000_000),
                    },
                    PathSegment::Close,
                ],
                bbox: Rect::new(20_000_000, 20_000_000, 40_000_000, 40_000_000),
                fill: Some([0.1, 0.2, 0.9, 1.0]),
                stroke: None,
                width: 0.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            },
        ],
    };
    for rotate in [0, 90] {
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 60.0,
            scale: 1.0,
            rotate,
        };
        let full = render(&list, &viewport).unwrap();
        let (fw, fh) = (full.width(), full.height());
        let (tx, ty, tw, th) = (17u32.min(fw - 1), 9u32.min(fh - 1), 23, 19);
        let tile = render_tile(&list, &viewport, tx, ty, tw, th).unwrap();
        // Analytic antialiasing is not bit-invariant when the path is
        // clipped by the tile bounds: edge pixels can differ by a few
        // coverage steps.  Everything else must match the full render.
        let mut differing = 0usize;
        let mut max_diff = 0i32;
        for row in 0..th {
            for col in 0..tw {
                let full_px = ((ty + row) * fw + tx + col) as usize * 4;
                let tile_px = (row * tw + col) as usize * 4;
                let diff = (0..4)
                    .map(|channel| {
                        (full.data()[full_px + channel] as i32
                            - tile.data()[tile_px + channel] as i32)
                            .abs()
                    })
                    .max()
                    .unwrap();
                if diff > 0 {
                    differing += 1;
                    max_diff = max_diff.max(diff);
                }
            }
        }
        assert!(
            max_diff <= 64 && differing * 50 < (tw * th) as usize,
            "rotate {rotate}: {differing} of {} pixels differ (max {max_diff})",
            tw * th
        );
    }
}

#[test]
fn user_unit_scales_the_viewport_once() {
    let page = PageBox {
        user_unit_micro: 2_000_000,
        ..PageBox::default()
    };
    let viewport = Viewport::from_page_box(&page, 72.0);
    assert_eq!(viewport.pixel_width(), 1224);
    assert_eq!(viewport.pixel_height(), 1584);
}

#[test]
fn image_cache_bypass_skips_insert_but_keeps_read() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255, 0, 0, 0, 255, 0]),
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
    // Normal decode populates the cache.
    let cached = decode_image_cached(&image, None, 0, OFF).expect("decodes");
    let before = image_cache_bytes();
    assert!(before > 0);

    // A bypass decode of the same image still reads from the cache.
    let hit =
        with_image_cache_disabled(|| decode_image_cached(&image, None, 0, OFF).expect("read"));
    assert!(Arc::ptr_eq(&cached, &hit));
    assert_eq!(image_cache_bytes(), before, "bypass read grew the cache");

    // A bypass decode of a different image does not insert.
    let other = ImageData {
        lab: false,
        mask_image: None,
        data: Arc::new(vec![0, 0, 255, 0, 0, 255]),
        ..image.clone()
    };
    with_image_cache_disabled(|| {
        decode_image_cached(&other, None, 0, OFF).expect("decodes but not cached");
    });
    assert_eq!(image_cache_bytes(), before, "bypass insert grew the cache");

    // The next normal decode inserts again.
    let third = ImageData {
        lab: false,
        mask_image: None,
        data: Arc::new(vec![0, 0, 255, 255, 0, 0]),
        ..image.clone()
    };
    decode_image_cached(&third, None, 0, OFF).expect("decodes and caches");
    assert!(image_cache_bytes() > before, "normal decode did not insert");
}

#[test]
fn decoded_images_are_cached_between_draws() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255, 0, 0, 0, 255, 0]),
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
    let first = decode_image_cached(&image, None, 0, OFF).expect("decodes");
    let second = decode_image_cached(&image, None, 0, OFF).expect("cached");
    assert!(Arc::ptr_eq(&first, &second));

    // A different data buffer is a different image, not a cache hit.
    let mut other = image.clone();
    other.data = Arc::new(other.data.as_ref().clone());
    let third = decode_image_cached(&other, None, 0, OFF).expect("decodes");
    assert!(!Arc::ptr_eq(&first, &third));
}

#[test]
fn image_matrix_mirrors_the_picture() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255, 0, 0, 0, 255, 0]),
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
    let render_image = |matrix: [f32; 6]| {
        let list = DisplayList {
            ops: vec![DrawOp::Image {
                bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                image: Arc::new(image.clone()),
                matrix,
                tint: None,
                ink: None,
                intent: 0,
                bpc: None,
                alpha: 1.0,
                blend: crate::BlendMode::Normal,
            }],
        };
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let pixel = |x: usize| {
            let offset = (50 * pixmap.width() as usize + x) * 4;
            pixmap.data()[offset..offset + 4].to_vec()
        };
        (pixel(10), pixel(90))
    };
    let (left, right) = render_image([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    assert_eq!(left, vec![255, 0, 0, 255]);
    assert_eq!(right, vec![0, 255, 0, 255]);
    let (left, right) = render_image([-1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
    assert_eq!(left, vec![0, 255, 0, 255]);
    assert_eq!(right, vec![255, 0, 0, 255]);
}

#[test]
fn image_mask_paints_sample_zero_and_inverts_with_decode() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0b1000_0000]),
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
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decodes");
    assert_eq!(rgba, vec![255, 255, 255, 0, 255, 255, 255, 255]);

    let inverted = ImageData {
        lab: false,
        mask_image: None,
        decode: Some(Arc::new(vec![1.0, 0.0])),
        ..image
    };
    let (_, _, rgba) = decode_image_rgba(&inverted, 0, OFF).expect("decodes");
    assert_eq!(rgba, vec![255, 255, 255, 255, 255, 255, 255, 0]);
}

/// Bilinear sampling reads pixel centres, so a quad thinner than one
/// device pixel falls between them and used to paint nothing at all.
/// bjorner-vdm-ipsj-20oct06 draws three such rules: a 1x1 stencil
/// stretched to 280 x 0.48 px under a rotated matrix.
#[test]
fn a_sub_pixel_rotated_image_snaps_out_to_whole_pixels() {
    let image = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0]),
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
    let list = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 100_000_000, 200_000_000),
            image: Arc::new(image),
            // A 100 px tall, 0.5 px wide bar: x 49.5..50, y 50..150.
            matrix: [0.0, -100.0, -0.5, 0.0, 50.0, 150.0],
            tint: Some([0.0, 0.0, 0.0, 1.0]),
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 300.0,
        height: 200.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset]
    };
    let painted: usize = (50..150).filter(|y| pixel(49, *y) < 128).count();
    assert!(
        painted > 95,
        "the 0.5 px bar must survive: {painted}/100 rows inked"
    );
    assert_eq!(pixel(60, 100), 255, "nothing outside the bar");
}

/// A `/Decode [1 0]` on a gray image must be applied once, and to every
/// channel.  The post-codec /Decode step walked only component 0 of the
/// already-replicated RGBA buffer, so a CCITT strip (white 255 -> red 0)
/// came out cyan (0,255,255); `s026153_ISO_IEC_14977_1996(E).pdf` is 135
/// such strips and rendered as a solid cyan page.
#[test]
fn a_gray_ccitt_image_applies_decode_once_and_stays_gray() {
    let image = ImageData {
        lab: false,
        width: 4958,
        height: 52,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Ccitt {
            k: -1,
            columns: 4958,
            black_is_1: false,
        },
        data: Arc::new(vec![
            38, 160, 62, 3, 128, 209, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
            248, 0, 128, 8,
        ]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: Some(Arc::new(vec![1.0, 0.0])),
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (width, height, rgba) = decode_image_rgba(&image, 0, OFF).expect("decodes");
    assert_eq!((width, height), (4958, 52));
    // The strip starts with eight clear bits, which /Decode [1 0] turns
    // white; a second application would make it black.
    assert_eq!(&rgba[..4], &[255, 255, 255, 255]);
    assert!(
        rgba.chunks_exact(4)
            .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2]),
        "a gray image must not develop a hue"
    );
}

/// One-dimensional Group 3 (`/K 0`) rows decode from the T.4 run codes,
/// both with EOL-framed rows (PDF `/EndOfLine true`) and with bare
/// width-delimited rows (`/EndOfLine false`).  The rows paint through the
/// image-mask rule like Group 4.
#[test]
fn ccitt_group3_rows_decode_with_and_without_eol() {
    let image = |k: i16, black_is_1: bool, data: Vec<u8>| ImageData {
        lab: false,
        width: 8,
        height: 3,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Ccitt {
            k,
            columns: 8,
            black_is_1,
        },
        data: Arc::new(data),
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
    let painted = |image: &ImageData| -> Vec<String> {
        let (width, height, rgba) = decode_image_rgba(image, 0, OFF).expect("decodes");
        assert_eq!((width, height), (8, 3));
        rgba.as_chunks::<4>()
            .0
            .chunks(width as usize)
            .map(|row| {
                row.iter()
                    .map(|pixel| if pixel[3] == 255 { '#' } else { '.' })
                    .collect()
            })
            .collect()
    };
    let framed = image(
        0,
        false,
        vec![
            0x00, 0x19, 0x80, 0x09, 0xaa, 0x1d, 0x0e, 0x87, 0x43, 0x80, 0x09, 0xaf, 0x18, 0xe0,
        ],
    );
    assert_eq!(
        painted(&framed),
        vec!["........", "#.#.#.#.", "##...##."]
    );
    let bare = image(
        0,
        false,
        vec![0x99, 0xaa, 0x1d, 0x0e, 0x87, 0x43, 0x9a, 0xf1, 0x8e],
    );
    assert_eq!(painted(&bare), vec!["........", "#.#.#.#.", "##...##."]);
    let inverted = image(
        0,
        true,
        vec![
            0x00, 0x19, 0x80, 0x09, 0xaa, 0x1d, 0x0e, 0x87, 0x43, 0x80, 0x09, 0xaf, 0x18, 0xe0,
        ],
    );
    let flipped = painted(&inverted);
    assert_eq!(flipped[0], "########");
    assert_eq!(flipped[1], ".#.#.#.#");
}

#[test]
fn ccitt_group3_mixed_rows_decode_1d_and_2d_lines() {
    let image = ImageData {
        lab: false,
        width: 8,
        height: 3,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Ccitt {
            k: 1,
            columns: 8,
            black_is_1: false,
        },
        data: Arc::new(vec![0x00, 0x1c, 0xc0, 0x05, 0x00, 0x11, 0x35, 0x14]),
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
    let bits = crate::cpu::image::decode_ccitt_bits(&image, 1, 8, false).expect("decodes");
    assert_eq!(bits, vec![0xff, 0xff, 0x00]);
}

/// Malformed Group 3 bytes draw nothing rather than painting the compressed
/// payload as samples.
#[test]
fn an_undecoded_fax_group_draws_nothing() {
    let image = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Ccitt {
            k: 0,
            columns: 8,
            black_is_1: false,
        },
        data: Arc::new(vec![0xff, 0xff, 0xff, 0xff]),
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
    assert!(decode_image_rgba(&image, 0, OFF).is_none());
}

/// The 8x8 stencil of the tiling pattern in the corpus page
/// `fx/other/3bigpreview.pdf` (object 212): `/Filter [/ASCII85Decode
/// /CCITTFaxDecode]`, `/K -1`, `/Columns 8`.  The bytes below are what
/// ASCII85 leaves, and the rows are what pdfium's fax module and libtiff
/// both decode from them; sample 0 (black) paints the image mask.
#[test]
fn ccitt_group4_rows_decode_to_the_pdf_sample_order() {
    let image = ImageData {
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
    let painted = |image: &ImageData| -> Vec<String> {
        let (width, height, rgba) = decode_image_rgba(image, 0, OFF).expect("decodes");
        assert_eq!((width, height), (8, 8));
        rgba.as_chunks::<4>()
            .0
            .chunks(width as usize)
            .map(|row| {
                row.iter()
                    .map(|pixel| if pixel[3] == 255 { '#' } else { '.' })
                    .collect()
            })
            .collect()
    };
    assert_eq!(
        painted(&image),
        vec![
            "####....", ".####...", "..#..#..", ".#....#.", "#....###", ".....###", "....#.#.",
            "...#...#",
        ]
    );
    // `/BlackIs1` flips the buffer before the mask reads it, so the
    // painted pixels become the white ones.
    let inverted = ImageData {
        filter: ImageFilter::Ccitt {
            k: -1,
            columns: 8,
            black_is_1: true,
        },
        ..image
    };
    let flipped = painted(&inverted);
    assert_eq!(flipped[0], "....####");
}

#[test]
fn image_mask_uses_the_fill_colour_tint() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0b1000_0000]),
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
    let list = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            image: Arc::new(image),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            tint: Some([1.0, 0.0, 0.0, 1.0]),
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize| {
        let offset = (50 * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    // Sample 1 (left half) is transparent, sample 0 (right half) is red.
    assert_eq!(pixel(10), vec![255, 255, 255, 255]);
    assert_eq!(pixel(90), vec![255, 0, 0, 255]);
}

#[test]
fn grayscale_decode_array_inverts() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0b1000_0000]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: Some(Arc::new(vec![1.0, 0.0])),
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decodes");
    assert_eq!(rgba, vec![0, 0, 0, 255, 255, 255, 255, 255]);
}

#[test]
fn indexed_colour_key_uses_the_raw_index() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Indexed,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 1]),
        palette: Some(Arc::new(vec![[255, 0, 0], [0, 255, 0]])),
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: Some(Arc::new(vec![0, 0])),
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decodes");
    assert_eq!(rgba, vec![255, 0, 0, 0, 0, 255, 0, 255]);
}

/// An /Indexed image whose base is an ICC RGB LUT keeps the source
/// components, so the palette converts under the paint-time intent rather
/// than reusing the parse-time intent 0 / BPC off bytes.
#[test]
fn an_indexed_icc_rgb_palette_converts_under_the_intent() {
    let profile = Arc::new(crate::IccProfile::Rgb(crate::RgbProfile::Lut(
        crate::cmyk_icc::RgbLutTransform::parse(&rgb_lut_profile()).expect("rgb lut"),
    )));
    let sources = Arc::new(vec![[0u8, 0, 0, 0], [255, 0, 0, 0], [0, 255, 0, 0]]);
    let convert = |source: [u8; 4], intent: u8| -> [u8; 3] {
        let rgb = profile
            .convert_components(
                &[
                    f32::from(source[0]) / 255.0,
                    f32::from(source[1]) / 255.0,
                    f32::from(source[2]) / 255.0,
                    f32::from(source[3]) / 255.0,
                ],
                intent,
                OFF,
            )
            .expect("convert");
        [
            (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    };
    let baked = sources
        .iter()
        .map(|source| convert(*source, 0))
        .collect::<Vec<_>>();
    let image = ImageData {
        lab: false,
        width: 3,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Indexed,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 1, 2]),
        palette: Some(Arc::new(baked.clone())),
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: Some(Arc::clone(&profile)),
        palette_src: Some(Arc::clone(&sources)),
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (_, _, baked_rgba) = decode_image_rgba(&image, 0, OFF).expect("intent 0");
    let (_, _, relative_rgba) = decode_image_rgba(&image, 1, OFF).expect("intent 1");
    assert_eq!(
        &baked_rgba[..3],
        &baked[0],
        "intent 0 keeps the baked palette"
    );
    assert_ne!(relative_rgba, baked_rgba, "the relative table differs");
    for (index, source) in sources.iter().enumerate() {
        assert_eq!(
            &relative_rgba[index * 4..index * 4 + 3],
            &convert(*source, 1)
        );
    }
    // Without an ICC base the palette is used as stored for every intent.
    let mut plain = image.clone();
    plain.palette_icc = None;
    plain.palette_src = None;
    let (_, _, plain_default) = decode_image_rgba(&plain, 0, OFF).expect("plain");
    let (_, _, plain_relative) = decode_image_rgba(&plain, 1, OFF).expect("plain");
    assert_eq!(plain_default, plain_relative);
    assert_eq!(&plain_default[..3], &baked[0]);
    // The cache key must distinguish the retained source palette.
    let mut other = image.clone();
    other.palette_src = Some(Arc::new(vec![[9, 9, 9, 9]; 3]));
    assert!(
        image_cache_key(&image, None, 0, 0, OFF) != image_cache_key(&other, None, 0, 0, OFF),
        "the source palette must split the cache entry"
    );
}

#[test]
fn image_smask_suppresses_the_colour_key_mask() {
    let mask = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255]),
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
    let image = ImageData {
        lab: false,
        mask_image: None,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: Some(Arc::new(vec![0, 0])),
        decode: None,
        image_mask: false,
        smask: Some(Arc::new(mask)),
        matte: None,
        icc: None,
        interpolate: false,
    };
    let pixmap = decode_image(&image, 0, OFF).expect("decodes");
    assert_eq!(pixmap.data()[3], 255);
}

#[test]
fn indexed_image_uses_palette_and_colour_key_mask() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Indexed,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 1]),
        palette: Some(Arc::new(vec![[0, 0, 0], [0, 255, 0]])),
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: Some(Arc::new(vec![0, 0, 0, 0, 0, 0])),
        decode: None,
        image_mask: false,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decodes");
    assert_eq!(rgba, vec![0, 0, 0, 0, 0, 255, 0, 255]);
}

#[test]
fn dashed_strokes_leave_gaps() {
    let line = |dash: Option<Vec<f32>>| DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(Point::new(10_000_000, 50_000_000)),
            PathSegment::LineTo(Point::new(90_000_000, 50_000_000)),
        ],
        bbox: Rect::new(10_000_000, 49_000_000, 90_000_000, 51_000_000),
        fill: None,
        stroke: Some(Box::new([1.0, 0.0, 0.0, 1.0])),
        width: 2.0,
        stroke_style: dash.map(|dash| {
            Arc::new(crate::StrokeStyle {
                dash,
                ..crate::StrokeStyle::default()
            })
        }),
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: crate::BlendMode::Normal,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let red_pixels = |op: DrawOp| {
        let list = DisplayList { ops: vec![op] };
        let pixmap = render(&list, &viewport).unwrap();
        pixmap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[0] > 200 && pixel[1] < 80)
            .count()
    };
    let solid = red_pixels(line(None));
    let dashed = red_pixels(line(Some(vec![5.0, 5.0])));
    assert!(dashed > 0, "dashes must paint");
    assert!(
        dashed < solid,
        "dashes must leave gaps: {dashed} vs {solid}"
    );
}

#[test]
fn even_odd_clip_masks_the_overlap() {
    let square = |left: i64, bottom: i64, right: i64, top: i64| {
        vec![
            PathSegment::MoveTo(Point::new(left, bottom)),
            PathSegment::LineTo(Point::new(right, bottom)),
            PathSegment::LineTo(Point::new(right, top)),
            PathSegment::LineTo(Point::new(left, top)),
            PathSegment::Close,
        ]
    };
    let mut segments = square(10_000_000, 10_000_000, 90_000_000, 90_000_000);
    segments.extend(square(40_000_000, 40_000_000, 60_000_000, 60_000_000));
    let fill_page = DrawOp::Path {
        segments: square(0, 0, 100_000_000, 100_000_000),
        bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
        fill: Some([1.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: crate::BlendMode::Normal,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let centre = |even_odd: bool| {
        let list = DisplayList {
            ops: vec![DrawOp::Clip {
                bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                segments: segments.clone().into(),
                even_odd,
                stroke: None,
                ops: vec![fill_page.clone()],
            }],
        };
        let pixmap = render(&list, &viewport).unwrap();
        let offset = (50 * pixmap.width() as usize + 50) * 4;
        let pixel = pixmap.data()[offset..offset + 4].to_vec();
        pixel
    };
    // Both squares wind the same way: nonzero fills the inner square,
    // even-odd punches a hole.
    assert_eq!(centre(false), vec![255, 0, 0, 255]);
    assert_eq!(centre(true), vec![255, 255, 255, 255]);
}

#[test]
fn a_soft_mask_modulates_the_group_alpha() {
    let rect = |color: [f32; 4]| DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(Point::new(0, 0)),
            PathSegment::LineTo(Point::new(100_000_000, 0)),
            PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
            PathSegment::LineTo(Point::new(0, 100_000_000)),
            PathSegment::Close,
        ],
        bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
        fill: Some(color),
        stroke: None,
        width: 1.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: crate::BlendMode::Normal,
    };
    let list = DisplayList {
        ops: vec![DrawOp::SoftMask {
            blend: crate::BlendMode::Normal,
            mask: Arc::new(DisplayList {
                ops: vec![rect([0.5, 0.5, 0.5, 1.0])],
            }),
            luminance: true,
            transfer: None,
            backdrop: None,
            ops: vec![rect([1.0, 0.0, 0.0, 1.0])],
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let offset = (50 * pixmap.width() as usize + 50) * 4;
    let pixel = &pixmap.data()[offset..offset + 4];
    assert!(pixel[0] > 240 && pixel[1] > 100 && pixel[1] < 160);
}

#[test]
fn a_transparency_group_blends_with_the_background() {
    let list = DisplayList {
        ops: vec![DrawOp::Group {
            alpha: 0.5,
            blend: crate::BlendMode::Normal,
            isolated: true,
            knockout: false,
            ops: vec![DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(0, 0)),
                    PathSegment::LineTo(Point::new(100_000_000, 0)),
                    PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
                    PathSegment::LineTo(Point::new(0, 100_000_000)),
                    PathSegment::Close,
                ],
                bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                fill: Some([1.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 1.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            }],
            gray: false,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let offset = (50 * pixmap.width() as usize + 50) * 4;
    let pixel = &pixmap.data()[offset..offset + 4];
    assert!(pixel[0] > 240 && pixel[1] > 100 && pixel[1] < 160);
}

#[test]
fn image_soft_masks_premultiply_colour_channels() {
    let make =
        |color_space: ImageColorSpace, data: Vec<u8>, smask: Option<Arc<ImageData>>| ImageData {
            lab: false,
            mask_image: None,
            width: 1,
            height: 1,
            bits_per_component: 8,
            color_space,
            filter: ImageFilter::Raw,
            data: Arc::new(data),
            palette: None,
            cmyk_palette: None,
            cmyk_palette_icc: None,
            palette_icc: None,
            palette_src: None,
            mask_ranges: None,
            decode: None,
            image_mask: false,
            smask,
            matte: None,
            icc: None,
            interpolate: false,
        };
    let mask = make(ImageColorSpace::Gray, vec![128], None);
    let image = make(
        ImageColorSpace::Rgb,
        vec![200, 100, 50],
        Some(Arc::new(mask)),
    );
    let pixmap = decode_image(&image, 0, OFF).unwrap();
    let pixel = &pixmap.data()[..4];
    // tiny-skia expects premultiplied RGBA: with the /SMask alpha at 128
    // the colour channels must fold down or compositing reads garbage.
    assert_eq!(pixel[3], 128);
    assert_eq!(pixel[0], (200u16 * 128 / 255) as u8);
    assert_eq!(pixel[1], (100u16 * 128 / 255) as u8);
    assert_eq!(pixel[2], (50u16 * 128 / 255) as u8);
}

#[test]
fn a_cmyk_image_paints_with_its_own_blend() {
    let image = |color_space: ImageColorSpace, data: Vec<u8>| ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space,
        filter: ImageFilter::Raw,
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
    let image_op = |image: ImageData| DrawOp::Image {
        bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
        image: Arc::new(image),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        tint: None,
        ink: None,
        intent: 0,
        bpc: None,
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
    };
    let blue = page_rect([0.0, 0.0, 1.0, 1.0], crate::BlendMode::Normal);
    // A white DeviceCMYK image over blue covers the blue.  pdfium's image
    // renderer asks for Darken on the CMYK direct path
    // (cpdf_imagerenderer.cpp:177-184), but its device paints the image
    // with the graphics-state blend; the hint is not observable in
    // pdfium, pdf.js or MuPDF output, and emulating it darkened every
    // CMYK image over content (125944523.pdf 0.0006 -> 0.0020).
    let cmyk = render_centre(vec![
        blue.clone(),
        image_op(image(ImageColorSpace::Cmyk, vec![0, 0, 0, 0])),
    ]);
    assert_eq!(cmyk, [255, 255, 255, 255]);
    let rgb = render_centre(vec![
        blue.clone(),
        image_op(image(ImageColorSpace::Rgb, vec![255, 255, 255])),
    ]);
    assert_eq!(rgb, [255, 255, 255, 255]);
}

#[test]
fn image_own_smask_suppresses_the_graphics_state_soft_mask() {
    let grayscale = |value: u8| ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![value]),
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
    let red = |smask: Option<Arc<ImageData>>| ImageData {
        lab: false,
        mask_image: None,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255, 0, 0]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask,
        matte: None,
        icc: None,
        interpolate: false,
    };
    // The graphics-state mask is a 50% grey page: luminance 128.
    let mask = DisplayList {
        ops: vec![page_rect([0.5, 0.5, 0.5, 1.0], crate::BlendMode::Normal)],
    };
    let image_op = |image: ImageData| DrawOp::Image {
        bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
        image: Arc::new(image),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        tint: None,
        ink: None,
        intent: 0,
        bpc: None,
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
    };
    let masked_image = |image: ImageData| DrawOp::SoftMask {
        blend: crate::BlendMode::Normal,
        mask: Arc::new(mask.clone()),
        luminance: true,
        transfer: None,
        backdrop: None,
        ops: vec![image_op(image)],
    };
    // The image's own /SMask wins: the graphics-state mask is discarded.
    let own = render_centre(vec![masked_image(red(Some(Arc::new(grayscale(255)))))]);
    assert_eq!(own, [255, 0, 0, 255]);
    // Without an image /SMask the graphics-state mask still applies.
    let inherited = render_centre(vec![masked_image(red(None))]);
    assert_eq!(inherited[0], 255);
    assert!(
        (120..=136).contains(&inherited[1]) && (120..=136).contains(&inherited[2]),
        "{inherited:?}"
    );

    // A clip wrapped around the exempt image is split along the
    // exemption boundary: the image keeps the clip but not the
    // graphics-state mask.
    let clip = DrawOp::Clip {
        bbox: Rect::new(0, 0, 50_000_000, 100_000_000),
        segments: vec![
            PathSegment::MoveTo(Point::new(0, 0)),
            PathSegment::LineTo(Point::new(50_000_000, 0)),
            PathSegment::LineTo(Point::new(50_000_000, 100_000_000)),
            PathSegment::LineTo(Point::new(0, 100_000_000)),
            PathSegment::Close,
        ]
        .into(),
        even_odd: false,
        stroke: None,
        ops: vec![image_op(red(Some(Arc::new(grayscale(255)))))],
    };
    let list = DisplayList {
        ops: vec![DrawOp::SoftMask {
            blend: crate::BlendMode::Normal,
            mask: Arc::new(mask),
            luminance: true,
            transfer: None,
            backdrop: None,
            ops: vec![clip],
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    assert_eq!(pixel(25, 50), vec![255, 0, 0, 255]);
    assert_eq!(pixel(75, 50), vec![255, 255, 255, 255]);
}

#[test]
fn luminance_soft_masks_use_rec601_weights_and_transfer() {
    // A pure red mask group: Rec.601 gives (30 * 255) / 100 = 76, not
    // tiny-skia's Rec.709 result.
    let mask = DisplayList {
        ops: vec![page_rect([1.0, 0.0, 0.0, 1.0], crate::BlendMode::Normal)],
    };
    let masked = |transfer: Option<Arc<[u8; 256]>>| DrawOp::SoftMask {
        blend: crate::BlendMode::Normal,
        mask: Arc::new(mask.clone()),
        luminance: true,
        transfer,
        backdrop: None,
        ops: vec![page_rect([0.0, 0.0, 1.0, 1.0], crate::BlendMode::Normal)],
    };
    let plain = render_centre(vec![masked(None)]);
    // 30% blue over white.
    assert!(
        (170..=185).contains(&plain[0]) && (170..=185).contains(&plain[1]) && plain[2] == 255,
        "{plain:?}"
    );

    // The /TR LUT is indexed by the Rec.601 luminance byte: only index
    // 76 is opaque, everything else is transparent.
    let mut transfer = [0u8; 256];
    transfer[76] = 255;
    let filtered = render_centre(vec![masked(Some(Arc::new(transfer)))]);
    assert_eq!(filtered, [0, 0, 255, 255]);
}

#[test]
fn a_soft_mask_uses_its_bc_backdrop() {
    // An empty luminosity mask shows the backdrop: the default black
    // hides the mark, while a 50% grey /BC leaves half coverage.
    let empty = DisplayList::default();
    let masked = |backdrop: Option<[f32; 4]>| DrawOp::SoftMask {
        blend: crate::BlendMode::Normal,
        mask: Arc::new(empty.clone()),
        luminance: true,
        transfer: None,
        backdrop,
        ops: vec![page_rect([0.0, 0.0, 1.0, 1.0], crate::BlendMode::Normal)],
    };
    assert_eq!(render_centre(vec![masked(None)]), [255, 255, 255, 255]);
    let half = render_centre(vec![masked(Some([0.5, 0.5, 0.5, 1.0]))]);
    assert!(
        (120..=135).contains(&half[0]) && (120..=135).contains(&half[1]) && half[2] == 255,
        "{half:?}"
    );
}

#[test]
fn stretch_weights_sums_to_one() {
    // Minification of 1181 source columns to 214 (example_009's photo).
    for weights in stretch_weights(214, 1181) {
        let sum: u64 = weights.iter().map(|(_, w)| u64::from(*w)).sum();
        assert_eq!(sum, 1 << 16);
    }
    // Magnification keeps a single full-weight source sample.
    for weights in stretch_weights(8, 3) {
        assert_eq!(weights.len(), 1);
        assert_eq!(weights[0].1, 1 << 16);
    }
}

#[test]
fn pdfium_stretch_area_averages_when_minifying() {
    let mut pixmap = Pixmap::new(4, 1).unwrap();
    for (x, value) in [0u8, 85, 170, 255].iter().enumerate() {
        pixmap.data_mut()[x * 4..x * 4 + 4].copy_from_slice(&[*value, *value, *value, 255]);
    }
    let out = pdfium_stretch(pixmap.as_ref(), 2, 1, false).unwrap();
    assert_eq!(out.width(), 2);
    // Each destination pixel averages its 2x source footprint.
    assert_eq!(out.data()[0], 42);
    assert_eq!(out.data()[4], 212);
    assert_eq!(out.data()[3], 255);
}

#[test]
fn pdfium_stretch_nearest_samples_when_magnifying() {
    let mut pixmap = Pixmap::new(2, 1).unwrap();
    for (x, value) in [10u8, 200].iter().enumerate() {
        pixmap.data_mut()[x * 4..x * 4 + 4].copy_from_slice(&[*value, *value, *value, 255]);
    }
    let out = pdfium_stretch(pixmap.as_ref(), 4, 1, false).unwrap();
    // Centre sampling: 0.25->src 0, 0.75->src 0, 1.25->src 1, 1.75->src 1.
    for (x, expected) in [10u8, 10, 200, 200].iter().enumerate() {
        assert_eq!(out.data()[x * 4], *expected);
    }
}

#[test]
fn pdfium_stretch_bilinear_samples_when_interpolating() {
    let mut pixmap = Pixmap::new(2, 1).unwrap();
    for (x, value) in [10u8, 200].iter().enumerate() {
        pixmap.data_mut()[x * 4..x * 4 + 4].copy_from_slice(&[*value, *value, *value, 255]);
    }
    let out = pdfium_stretch(pixmap.as_ref(), 4, 1, true).unwrap();
    // Two-tap bilinear at the mapped point: 0.75/0.25, 0.25/0.75.
    assert_eq!(out.data()[0], 10);
    assert_eq!(out.data()[4], 57);
    assert_eq!(out.data()[8], 152);
    assert_eq!(out.data()[12], 200);
    // Minification keeps pdfium's area-average weights even when
    // /Interpolate is set (the rule pins MinificationFilter).
    let out = pdfium_stretch(pixmap.as_ref(), 1, 1, true).unwrap();
    assert_eq!(out.data()[0], 105);
}

#[test]
fn pdfium_geometric_force_bilinear_rule() {
    // matte.pdf: 50x50 -> 40x60: dest_h/8 = 7 < 2500/40 = 62 -> bilinear.
    assert!(pdfium_forces_bilinear(40, 60, 50, 50));
    // A large magnification keeps nearest: 500/8 = 62 < 2500/500 = 5 is
    // false.
    assert!(!pdfium_forces_bilinear(500, 500, 50, 50));
    // A thumbnail of a huge photo minifies: 64/8 = 8 < 25_000_000/64.
    assert!(pdfium_forces_bilinear(64, 64, 5000, 5000));
}

#[test]
fn pdfium_stretch_passthrough_at_one_to_one() {
    let mut pixmap = Pixmap::new(3, 2).unwrap();
    for x in 0..3 {
        pixmap.data_mut()[x * 4..x * 4 + 4].copy_from_slice(&[x as u8 * 80, 0, 0, 255]);
    }
    assert!(pdfium_stretch(pixmap.as_ref(), 3, 2, false).is_none());
}

/// Verifies that a gradient with a non-identity fill transform (Y-flip)
/// still produces correct colours 鈥?matching pdfium's rendering where
/// the gradient axis direction accounts for the flip.
/// 2048-stop gradient with Y-flip: same as above but with many stops,
/// exercising the general Gradient stage (not EvenlySpaced2StopGradient).
#[test]
fn many_stop_gradient_with_y_flip_produces_correct_colours() {
    let n = 2048;
    let stops: Vec<(f32, [f32; 4])> = (0..n)
        .map(|i| {
            let t = i as f32 / (n - 1) as f32;
            // Simple red鈫抌lue interpolation
            let r = 1.0 - t;
            let b = t;
            (t, [r, 0.0, b, 1.0])
        })
        .collect();
    let list = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(0, 0, 500_000_000, 500_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [50_000_000.0, 50_000_000.0],
                    end: [450_000_000.0, 465_000_000.0],
                },
                stops,
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 500.0,
        height: 500.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let row = 250;
    let offset_at = |x: usize| (row * pixmap.width() as usize + x) * 4;
    // At x=55 (near gradient start): should be red-dominant
    let r_start = pixmap.data()[offset_at(55)];
    let b_start = pixmap.data()[offset_at(55) + 2];
    // At x=445 (near gradient end): should be blue-dominant
    let r_end = pixmap.data()[offset_at(445)];
    let b_end = pixmap.data()[offset_at(445) + 2];
    println!(
        "2048 stops: at x=55 r={} b={}; at x=445 r={} b={}",
        r_start, b_start, r_end, b_end
    );
    assert!(r_start > b_start, "start should be red-dominant");
    assert!(b_end > r_end, "end should be blue-dominant");
}

#[test]
fn gradient_with_y_flip_transform_produces_correct_colours() {
    // Gradient from (50, 50) to (450, 465) in 碌pt (PDF user space, Y-up)
    let list = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(0, 0, 500_000_000, 500_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [50_000_000.0, 50_000_000.0],
                    end: [450_000_000.0, 465_000_000.0],
                },
                stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    // Viewport transform includes the Y-flip: maps 碌pt to device pixels (Y-down)
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 500.0,
        height: 500.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    // Sample a horizontal line at y=250 (centre of the page)
    // At x=50 (gradient start), the colour should be red
    // At x=450 (gradient end), the colour should be blue
    let row = 250;
    let offset_at = |x: usize| (row * pixmap.width() as usize + x) * 4;
    let r_start = pixmap.data()[offset_at(55)];
    let b_start = pixmap.data()[offset_at(55) + 2];
    let r_end = pixmap.data()[offset_at(445)];
    let b_end = pixmap.data()[offset_at(445) + 2];
    println!(
        "at x=55: r={} b={}; at x=445: r={} b={}",
        r_start, b_start, r_end, b_end
    );
    // At the start of the gradient (x鈮?0), red dominates
    assert!(r_start > b_start, "start should be red-dominant");
    // At the end of the gradient (x鈮?50), blue dominates
    assert!(b_end > r_end, "end should be blue-dominant");
}

#[test]
fn a_vertical_shading_matrix_composes_after_the_viewport() {
    // The shading matrix maps shading space to page space and the
    // viewport maps page space to device space, so the two compose as
    // shading *then* viewport.  Composing them the other way round (which
    // is what Transform::pre_concat does here: it applies its argument
    // first) turns the viewport's y translation into a shading-space
    // offset and pushes the whole gradient off the page, so every pixel
    // picks up the same end stop.  A gradient along x hides the mistake
    // because the offset lands in y; a vertical one does not, and that is
    // the soft mask of tcpdf/example_058.
    let list = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            shading: Arc::new(crate::ShadingData {
                // Shading space -> page space: a 2x scale plus a
                // translation, so the two composition orders differ.
                matrix: [2.0, 0.0, 0.0, 2.0, 10.0, 10.0],
                kind: crate::ShadingKind::Axial {
                    start: [0.0, 0.0],
                    end: [0.0, 40_000_000.0],
                },
                stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let at = |row: usize, col: usize| {
        let offset = (row * pixmap.width() as usize + col) * 4;
        (pixmap.data()[offset], pixmap.data()[offset + 2])
    };
    // The ramp covers page y 10..90, i.e. device rows 90..10.
    let (r_top, b_top) = at(25, 50);
    let (r_bottom, b_bottom) = at(75, 50);
    assert!(b_top > r_top, "top should be blue, got {r_top}/{b_top}");
    assert!(
        r_bottom > b_bottom,
        "bottom should be red, got {r_bottom}/{b_bottom}"
    );
}

#[test]
fn an_axial_shading_interpolates_across_the_page() {
    let list = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [0.0, 50_000_000.0],
                    end: [100_000_000.0, 50_000_000.0],
                },
                stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let left = (50 * pixmap.width() as usize + 5) * 4;
    let right = (50 * pixmap.width() as usize + 95) * 4;
    assert!(pixmap.data()[left] > pixmap.data()[left + 2]);
    assert!(pixmap.data()[right + 2] > pixmap.data()[right]);
}

#[test]
fn a_clip_group_masks_outside_pixels() {
    let list = DisplayList {
        ops: vec![DrawOp::Clip {
            bbox: Rect::new(0, 0, 10_000_000, 10_000_000),
            segments: Vec::new().into(),
            even_odd: false,
            stroke: None,
            ops: vec![DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(0, 0)),
                    PathSegment::LineTo(Point::new(100_000_000, 0)),
                    PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
                    PathSegment::LineTo(Point::new(0, 100_000_000)),
                    PathSegment::Close,
                ],
                bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                fill: Some([1.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 1.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            }],
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let inside = (95 * pixmap.width() as usize + 5) * 4;
    let outside = (50 * pixmap.width() as usize + 50) * 4;
    assert_eq!(&pixmap.data()[inside..inside + 4], &[255, 0, 0, 255]);
    assert_eq!(&pixmap.data()[outside..outside + 4], &[255, 255, 255, 255]);
}

#[test]
fn a_stroked_clip_masks_to_the_stroke_band() {
    // A clip whose path is stroked keeps only the 10-unit band around the
    // 20..80 rectangle; the filled interior stays untouchable.
    let segments = vec![
        PathSegment::MoveTo(Point::new(20_000_000, 20_000_000)),
        PathSegment::LineTo(Point::new(80_000_000, 20_000_000)),
        PathSegment::LineTo(Point::new(80_000_000, 80_000_000)),
        PathSegment::LineTo(Point::new(20_000_000, 80_000_000)),
        PathSegment::Close,
    ];
    let list = DisplayList {
        ops: vec![DrawOp::Clip {
            bbox: Rect::new(10_000_000, 10_000_000, 90_000_000, 90_000_000),
            segments: segments.into(),
            even_odd: false,
            stroke: Some(Arc::new(crate::ClipStroke {
                width: 10.0,
                style: None,
            })),
            ops: vec![DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(0, 0)),
                    PathSegment::LineTo(Point::new(100_000_000, 0)),
                    PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
                    PathSegment::LineTo(Point::new(0, 100_000_000)),
                    PathSegment::Close,
                ],
                bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                fill: Some([1.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 1.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            }],
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    // The left edge band covers x in [15, 25] at mid height; the centre
    // stays white and beyond the band is white again.
    assert_eq!(pixel(20, 50), vec![255, 0, 0, 255]);
    assert_eq!(pixel(50, 50), vec![255, 255, 255, 255]);
    assert_eq!(pixel(50, 10), vec![255, 255, 255, 255]);
}

fn tiling_cell_list(fill: [f32; 4]) -> DisplayList {
    DisplayList {
        ops: vec![DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(0, 0)),
                PathSegment::LineTo(Point::new(5_000_000, 0)),
                PathSegment::LineTo(Point::new(5_000_000, 10_000_000)),
                PathSegment::LineTo(Point::new(0, 10_000_000)),
                PathSegment::Close,
            ],
            bbox: Rect::new(0, 0, 5_000_000, 10_000_000),
            fill: Some(fill),
            stroke: None,
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }],
    }
}

/// A fractional step must place each cell at its own origin.  pdfium's
/// 8125 release (and the corpus goldens) step by the rounded-up cell
/// width instead, which lands tile 3 at 24 rather than 23 and keeps
/// drifting from there; ISO 32000-1 8.7.3.1 asks for multiples of
/// /XStep, so this is a reference gap we do not copy.
#[test]
fn a_fractional_step_places_every_tile_at_its_own_origin() {
    let origins: Vec<i32> = (0..4)
        .map(|col| tile_origin(Transform::identity(), 0.0, 0.0, col, 0, 7.68, 7.68).0)
        .collect();
    assert_eq!(origins, vec![0, 8, 15, 23]);
}

#[test]
fn a_tiling_pattern_cell_replicates_over_the_step_grid() {
    // A 10x10 cell with a red 5-wide stripe: tiles repeat every 10
    // units, and the white half is part of the same rasterised cell.
    let pattern = crate::TilingPatternData {
        cell: Arc::new(tiling_cell_list([1.0, 0.0, 0.0, 1.0])),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bbox: [0.0, 0.0, 10.0, 10.0],
        x_step: 10.0,
        y_step: 10.0,
        colored: true,
    };
    let list = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(0, 0, 50_000_000, 50_000_000),
            pattern: Arc::new(pattern),
            tint: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    assert_eq!(pixel(2, 95), vec![255, 0, 0, 255]);
    assert_eq!(pixel(12, 95), vec![255, 0, 0, 255]);
    assert_eq!(pixel(2, 85), vec![255, 0, 0, 255]);
    assert_eq!(pixel(7, 95), vec![255, 255, 255, 255]);
}

#[test]
fn an_image_cell_tiling_pattern_paints_its_image() {
    let image = crate::ImageData {
        lab: false,
        width: 2,
        height: 2,
        bits_per_component: 8,
        color_space: crate::ImageColorSpace::Rgb,
        filter: crate::ImageFilter::Raw,
        data: vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255].into(),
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
    let cell = DisplayList {
        ops: vec![DrawOp::Clip {
            bbox: Rect::new(10_000_000, 423_000_000, 42_000_000, 455_000_000),
            segments: Vec::new().into(),
            even_odd: false,
            stroke: None,
            ops: vec![DrawOp::Image {
                bbox: Rect::new(10_000_000, 423_000_000, 42_000_000, 455_000_000),
                image: Arc::new(image),
                matrix: [32.0, 0.0, 0.0, 32.0, 10.0, 423.0],
                tint: None,
                ink: None,
                intent: 0,
                bpc: None,
                alpha: 1.0,
                blend: crate::BlendMode::Normal,
            }],
        }],
    };
    let pattern = crate::TilingPatternData {
        cell: Arc::new(cell),
        matrix: [16.0, 0.0, 0.0, -16.0, 0.0, 475.0],
        bbox: [0.625, 1.25, 2.625, 3.25],
        x_step: 2.0,
        y_step: 2.0,
        colored: true,
    };
    let list = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(10_000_000, 391_000_000, 74_000_000, 455_000_000),
            pattern: Arc::new(pattern),
            tint: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 500.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    assert_eq!(pixel(20, 60), vec![255, 0, 0, 255]);
}

#[test]
fn an_uncoloured_tiling_pattern_cell_is_tinted() {
    let pattern = crate::TilingPatternData {
        // The cell's own colour is ignored for PaintType 2.
        cell: Arc::new(tiling_cell_list([1.0, 1.0, 1.0, 1.0])),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bbox: [0.0, 0.0, 10.0, 10.0],
        x_step: 10.0,
        y_step: 10.0,
        colored: false,
    };
    let list = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(0, 0, 50_000_000, 50_000_000),
            pattern: Arc::new(pattern),
            tint: Some([0.0, 0.0, 1.0, 1.0]),
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let offset = (95 * pixmap.width() as usize + 2) * 4;
    assert_eq!(&pixmap.data()[offset..offset + 4], &[0, 0, 255, 255]);
    let outside = (95 * pixmap.width() as usize + 7) * 4;
    assert_eq!(&pixmap.data()[outside..outside + 4], &[255, 255, 255, 255]);
}

#[test]
fn glyph_run_snaps_origins_and_corrects_the_advance() {
    let glyph = |x: f32, advance: f32| crate::GlyphSnap {
        origin: Point::new((x * 1_000_000.0).round() as i64, 50_000_000),
        advance: Point::new((advance * 1_000_000.0).round() as i64, 0),
        run: 1,
        size: 10.0,
        shape: 0,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let transform = skia_transform(viewport.transform());
    // Device origins 0.2, 0.8, 1.4 snap to 0, 1, 1.  The 0.6 gap against
    // the snapped 0 exceeds half a pixel, so the middle glyph corrects
    // one pixel towards the right (pdfium AdjustGlyphSpace).
    let shifts = glyph_run_shifts(
        &[glyph(0.2, 0.6), glyph(0.8, 0.6), glyph(1.4, 0.4)],
        transform,
        &viewport,
    );
    assert!((shifts[0].0 + 0.2).abs() < 1e-4, "{shifts:?}");
    assert!((shifts[1].0 - 1.2).abs() < 1e-4, "{shifts:?}");
    assert!((shifts[2].0 + 0.4).abs() < 1e-4, "{shifts:?}");
    assert!(shifts.iter().all(|shift| shift.1.abs() < 1e-4));

    // Text above 50 device units is an outline: no snapping.
    let mut large = glyph(0.2, 0.6);
    large.size = 60.0;
    assert_eq!(
        glyph_run_shifts(&[large], transform, &viewport),
        vec![(0.0, 0.0)]
    );
}

#[test]
fn a_rotated_page_rasterises_glyphs_upright() {
    // /Rotate 90 maps page (x, y) to device (y, x): the display matrix is
    // a transpose, so a glyph matrix built straight from it would come out
    // mirrored.  With the page's transpose undone, em +x still runs down
    // the bitmap (device +y) and em +y runs along it (device -x), i.e. the
    // mapping is a rotation of the em frame, not a reflection.
    let rotated = Transform::from_row(0.0, 1.0, 1.0, 0.0, 0.0, 0.0);
    let m = glyph_bitmap_matrix(rotated, true);
    let map = |x: f64, y: f64| (m[0] * x + m[1] * y, m[2] * x + m[3] * y);
    assert_eq!(map(1.0, 0.0), (0.0, 1.0));
    assert_eq!(map(0.0, 1.0), (-1.0, 0.0));
    // The determinant stays positive: a rotation, not a flip.
    assert!(m[0] * m[3] - m[1] * m[2] > 0.0);

    // An unrotated page keeps the old matrix: the device y flip lands on
    // the y row and the em x axis is untouched.
    let upright = Transform::from_row(1.0, 0.0, 0.0, -1.0, 0.0, 100.0);
    let m = glyph_bitmap_matrix(upright, false);
    let map = |x: f64, y: f64| (m[0] * x + m[1] * y, m[2] * x + m[3] * y);
    assert_eq!(map(1.0, 0.0), (1.0, 0.0));
    assert_eq!(map(0.0, 1.0), (0.0, 1.0));
}

/// An image carrying its own /SMask inside a soft-masked span is painted
/// without the graphics-state mask (pdfium drops the mask dictionary for
/// that object, cpdf_renderstatus.cpp:681-688).  The mask here is black, so
/// everything it covers disappears: the blue path must vanish and the red
/// image must survive, and neither survives when the image has no /SMask.
#[test]
fn an_image_with_its_own_smask_escapes_the_graphics_state_mask() {
    let solid = |rgb: [u8; 3], smask: bool| {
        let alpha = if smask {
            Some(std::sync::Arc::new(crate::ImageData {
                lab: false,
                width: 1,
                height: 1,
                bits_per_component: 8,
                color_space: crate::ImageColorSpace::Gray,
                filter: crate::ImageFilter::Raw,
                data: std::sync::Arc::new(vec![255]),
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
            }))
        } else {
            None
        };
        crate::ImageData {
            lab: false,
            width: 1,
            height: 1,
            bits_per_component: 8,
            color_space: crate::ImageColorSpace::Rgb,
            filter: crate::ImageFilter::Raw,
            data: std::sync::Arc::new(rgb.to_vec()),
            palette: None,
            cmyk_palette: None,
            cmyk_palette_icc: None,
            palette_icc: None,
            palette_src: None,
            mask_ranges: None,
            decode: None,
            image_mask: false,
            smask: alpha,
            mask_image: None,
            matte: None,
            icc: None,
            interpolate: false,
        }
    };
    let rect = |left: f32, bottom: f32, right: f32, top: f32| Rect {
        left: (left * 1_000_000.0) as i64,
        bottom: (bottom * 1_000_000.0) as i64,
        right: (right * 1_000_000.0) as i64,
        top: (top * 1_000_000.0) as i64,
    };
    let path = |left: f32, right: f32, fill: [f32; 4]| {
        let p = |x: f32, y: f32| Point {
            x: (x * 1_000_000.0) as i64,
            y: (y * 1_000_000.0) as i64,
        };
        let bbox = Rect {
            left: (left * 1_000_000.0) as i64,
            bottom: 0,
            right: (right * 1_000_000.0) as i64,
            top: 20_000_000,
        };
        DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(p(left, 0.0)),
                PathSegment::LineTo(p(right, 0.0)),
                PathSegment::LineTo(p(right, 20.0)),
                PathSegment::LineTo(p(left, 20.0)),
                PathSegment::Close,
            ],
            bbox,
            fill: Some(fill),
            stroke: None,
            width: 0.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }
    };

    let build = |image_smask: bool| DisplayList {
        ops: vec![DrawOp::SoftMask {
            mask: std::sync::Arc::new(DisplayList {
                ops: vec![path(0.0, 20.0, [0.0, 0.0, 0.0, 1.0])],
            }),
            luminance: true,
            blend: crate::BlendMode::Normal,
            transfer: None,
            backdrop: None,
            ops: vec![
                DrawOp::Image {
                    bbox: rect(0.0, 0.0, 10.0, 20.0),
                    image: std::sync::Arc::new(solid([255, 0, 0], image_smask)),
                    matrix: [10.0, 0.0, 0.0, 20.0, 0.0, 0.0],
                    tint: None,
                    ink: None,
                    intent: 0,
                    bpc: None,
                    alpha: 1.0,
                    blend: crate::BlendMode::Normal,
                },
                path(10.0, 20.0, [0.0, 0.0, 1.0, 1.0]),
            ],
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 20.0,
        height: 20.0,
        scale: 1.0,
        rotate: 0,
    };

    let exempt = render(&build(true), &viewport).unwrap();
    assert_eq!(
        exempt.pixel(5, 10).unwrap().red(),
        255,
        "the image must survive the mask"
    );
    assert_eq!(exempt.pixel(5, 10).unwrap().green(), 0);
    assert_eq!(
        exempt.pixel(15, 10).unwrap(),
        tiny_skia::PremultipliedColorU8::from_rgba(255, 255, 255, 255).unwrap(),
        "the path must be masked away"
    );

    // Without the /SMask nothing escapes: both halves stay white.
    let masked = render(&build(false), &viewport).unwrap();
    assert_eq!(masked.pixel(5, 10).unwrap().red(), 255);
    assert_eq!(masked.pixel(5, 10).unwrap().green(), 255);
    assert_eq!(masked.pixel(15, 10).unwrap().green(), 255);
}

#[test]
fn a_fractional_rectangle_snaps_each_edge_to_the_nearest_pixel() {
    // The rule that moved 76 corpus pages: each edge rounds to the nearest
    // whole pixel while the size stays ceil(w) x ceil(h), so 0.375 covers
    // pixel 0 (FRC_10_8.2.4) and 9.154 starts at pixel 9.  The whole-pixel
    // square in the glyph test never exercises the give-back branch.
    let rect = |l: f32, b: f32, r: f32, t: f32| {
        let p = |x: f32, y: f32| Point {
            x: (x * 1_000_000.0) as i64,
            y: (y * 1_000_000.0) as i64,
        };
        vec![
            PathSegment::MoveTo(p(l, b)),
            PathSegment::LineTo(p(r, b)),
            PathSegment::LineTo(p(r, t)),
            PathSegment::LineTo(p(l, t)),
            PathSegment::Close,
        ]
    };
    let snapped = |l: f32, b: f32, r: f32, t: f32| {
        let rect = snapped_fill_rect(&rect(l, b, r, t), Transform::identity()).unwrap();
        (rect.left(), rect.top(), rect.right(), rect.bottom())
    };

    // 0.375 -> 0 and 503.25 -> 504, then the larger slack (0.75 of a pixel
    // at the right) gives the pixel back: 0..503.
    assert_eq!(
        snapped(0.375, 0.375, 503.25, 359.25),
        (0.0, 0.0, 503.0, 359.0)
    );
    // 9.154 -> 9: the left edge moves up to the next whole pixel.
    assert_eq!(
        snapped(9.154, 9.0, 495.154, 351.0),
        (9.0, 9.0, 495.0, 351.0)
    );
    // A rectangle thinner than a pixel still covers one.
    assert_eq!(snapped(10.4, 10.4, 10.5, 10.5), (10.0, 10.0, 11.0, 11.0));
}

#[test]
fn a_glyph_is_painted_at_its_snapped_device_origin() {
    // A 1x1 square at page x=2.3 would leave a 70% coverage edge at
    // device pixel 2; snapping moves it to 2.0 so the pixel is solid.
    let square = |glyph: Option<Box<crate::GlyphSnap>>, rect_aa: bool| DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(Point::new(2_300_000, 5_000_000)),
            PathSegment::LineTo(Point::new(3_300_000, 5_000_000)),
            PathSegment::LineTo(Point::new(3_300_000, 6_000_000)),
            PathSegment::LineTo(Point::new(2_300_000, 6_000_000)),
            PathSegment::Close,
        ],
        bbox: Rect::new(2_300_000, 5_000_000, 3_300_000, 6_000_000),
        fill: Some([1.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 1.0,
        stroke_style: None,
        even_odd: false,
        glyph,
        rect_aa,
        blend: crate::BlendMode::Normal,
    };
    let snapped = crate::GlyphSnap {
        origin: Point::new(2_300_000, 5_000_000),
        advance: Point::new(1_000_000, 0),
        run: 7,
        size: 10.0,
        shape: 0,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 20.0,
        height: 20.0,
        scale: 1.0,
        rotate: 0,
    };
    let render_one = |glyph, rect_aa| {
        let list = DisplayList {
            ops: vec![square(glyph, rect_aa)],
        };
        render(&list, &viewport).unwrap()
    };
    let snapped_pixmap = render_one(Some(Box::new(snapped)), false);
    let offset = (14 * snapped_pixmap.width() as usize + 2) * 4;
    assert_eq!(
        &snapped_pixmap.data()[offset..offset + 4],
        &[255, 0, 0, 255]
    );
    // Without a glyph snap the same square still lands on whole pixels:
    // it is an axis-aligned, unstroked fill, which pdfium hands to
    // snapped_fill_rect instead of the antialiasing scan converter.
    let unsnapped_pixmap = render_one(None, false);
    let unsnapped = &unsnapped_pixmap.data()[offset..offset + 4];
    assert_eq!(unsnapped, &[255, 0, 0, 255]);
    // rect_aa is how pdfium paints a Type3 CharProc
    // (cpdf_renderstatus.cpp:1043): the same fill keeps its coverage
    // and the 70% edge pixel is a blend of red and white.
    let aa_pixmap = render_one(None, true);
    let aa = &aa_pixmap.data()[offset..offset + 4];
    assert!(aa[1] > 40, "{aa:?}");
}

#[test]
fn type_map_marks_text_over_vector_and_skips_page_background() {
    let list = DisplayList {
        ops: vec![
            page_rect([1.0, 1.0, 1.0, 1.0], crate::BlendMode::Normal),
            DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(10_000_000, 10_000_000)),
                    PathSegment::LineTo(Point::new(30_000_000, 10_000_000)),
                    PathSegment::LineTo(Point::new(30_000_000, 30_000_000)),
                    PathSegment::LineTo(Point::new(10_000_000, 30_000_000)),
                    PathSegment::Close,
                ],
                bbox: Rect::new(10_000_000, 10_000_000, 30_000_000, 30_000_000),
                fill: Some([0.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 0.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            },
            DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(40_000_000, 60_000_000)),
                    PathSegment::LineTo(Point::new(60_000_000, 60_000_000)),
                ],
                // A horizontal rule has a zero-height bbox; its stroke
                // width still marks the band as vector.
                bbox: Rect::new(40_000_000, 60_000_000, 60_000_000, 60_000_000),
                fill: None,
                stroke: Some(Box::new([0.0, 0.0, 0.0, 1.0])),
                width: 2.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: crate::BlendMode::Normal,
            },
            DrawOp::GlyphRun {
                font: "F1".to_string(),
                size: 10.0,
                origin: Point::new(15_000_000, 15_000_000),
                text: "A".to_string(),
                bbox: Rect::new(15_000_000, 15_000_000, 25_000_000, 25_000_000),
                blend: crate::BlendMode::Normal,
            },
        ],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let map = type_map(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * map.width() as usize + x) * 4;
        map.data()[offset..offset + 4].to_vec()
    };
    // The full-page white fill is the paper, not content.
    assert_eq!(pixel(50, 50), [0, 0, 0, 0]);
    // Vector-only corner of the square (the page y axis is flipped).
    assert_eq!(pixel(12, 80), [30, 160, 60, 255]);
    // A text run over the square outranks it.
    assert_eq!(pixel(20, 80), [220, 30, 30, 255]);
    // A zero-height stroked rule still labels its stroke band.
    assert_eq!(pixel(50, 40), [30, 160, 60, 255]);
}

#[test]
fn a_fractional_rectangle_clip_is_aliased() {
    // A 10.5..20.5 rectangle collapses to the integral device rect
    // [10, 21) x [79, 90): its edges get no coverage mask.
    let list = DisplayList {
        ops: vec![DrawOp::Clip {
            bbox: Rect::new(10_500_000, 10_500_000, 20_500_000, 20_500_000),
            segments: vec![
                PathSegment::MoveTo(Point::new(10_500_000, 10_500_000)),
                PathSegment::LineTo(Point::new(20_500_000, 10_500_000)),
                PathSegment::LineTo(Point::new(20_500_000, 20_500_000)),
                PathSegment::LineTo(Point::new(10_500_000, 20_500_000)),
                PathSegment::Close,
            ]
            .into(),
            even_odd: false,
            stroke: None,
            ops: vec![page_rect([1.0, 0.0, 0.0, 1.0], crate::BlendMode::Normal)],
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    // Page y 15 is device y 85.
    assert_eq!(pixel(9, 85), vec![255, 255, 255, 255]);
    assert_eq!(pixel(10, 85), vec![255, 0, 0, 255]);
    assert_eq!(pixel(20, 85), vec![255, 0, 0, 255]);
    assert_eq!(pixel(21, 85), vec![255, 255, 255, 255]);
}

#[test]
fn a_bogus_jpeg_sof_height_is_rewritten_from_the_image_box() {
    let mut data = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08];
    data.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x10]);
    data.extend_from_slice(&[0; 12]);
    let patched = patch_jpeg_dimensions(&data, 612, 792).expect("SOF found");
    assert_eq!(&patched[7..9], &792u16.to_be_bytes());
    assert_eq!(&patched[9..11], &612u16.to_be_bytes());
    assert_eq!(patch_jpeg_dimensions(b"not a jpeg", 1, 1), None);
}

#[test]
fn a_filled_rectangle_reaches_the_pixmap() {
    let list = DisplayList {
        ops: vec![DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(10_000_000, 10_000_000)),
                PathSegment::LineTo(Point::new(90_000_000, 10_000_000)),
                PathSegment::LineTo(Point::new(90_000_000, 90_000_000)),
                PathSegment::LineTo(Point::new(10_000_000, 90_000_000)),
                PathSegment::Close,
            ],
            bbox: Rect::new(10_000_000, 10_000_000, 90_000_000, 90_000_000),
            fill: Some([1.0, 0.0, 0.0, 1.0]),
            stroke: None,
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let offset = (50 * pixmap.width() as usize + 50) * 4;
    assert_eq!(&pixmap.data()[offset..offset + 4], &[255, 0, 0, 255]);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_bands_match_the_serial_pixmap() {
    let list = DisplayList {
        ops: vec![page_rect([0.2, 0.4, 0.6, 1.0], crate::BlendMode::Normal)],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 2.0,
        rotate: 0,
    };
    let serial = render(&list, &viewport).unwrap();
    let parallel = render_parallel(&list, &viewport, 4).unwrap();
    assert_eq!(serial.width(), parallel.width());
    assert_eq!(serial.height(), parallel.height());
    let mut max = 0u8;
    let mut changed = 0usize;
    for (left, right) in serial.data().iter().zip(parallel.data()) {
        let delta = left.abs_diff(*right);
        max = max.max(delta);
        if delta != 0 {
            changed += 1;
        }
    }
    assert!(max <= 1, "max channel delta {max}");
    assert!(changed < 256, "changed channels {changed}");
}

fn page_rect(fill: [f32; 4], blend: crate::BlendMode) -> DrawOp {
    DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(Point::new(0, 0)),
            PathSegment::LineTo(Point::new(100_000_000, 0)),
            PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
            PathSegment::LineTo(Point::new(0, 100_000_000)),
            PathSegment::Close,
        ],
        bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
        fill: Some(fill),
        stroke: None,
        width: 1.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend,
    }
}

fn render_centre(ops: Vec<DrawOp>) -> [u8; 4] {
    let list = DisplayList { ops };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let offset = (50 * pixmap.width() as usize + 50) * 4;
    pixmap.data()[offset..offset + 4]
        .try_into()
        .expect("four channels")
}

#[test]
fn group_alpha_is_applied_once_to_the_group_buffer() {
    let red = [1.0, 0.0, 0.0, 1.0];
    let grouped = render_centre(vec![DrawOp::Group {
        alpha: 0.5,
        blend: crate::BlendMode::Normal,
        isolated: true,
        knockout: false,
        ops: vec![page_rect(red, crate::BlendMode::Normal); 2],
        gray: false,
    }]);
    // The buffer fades once: 50% red over white.
    assert!(
        grouped[0] > 240 && (118..=136).contains(&grouped[1]),
        "{grouped:?}"
    );

    // Baking the alpha into each mark instead would reach 75%.
    let per_object = render_centre(vec![
        page_rect([1.0, 0.0, 0.0, 0.5], crate::BlendMode::Normal),
        page_rect([1.0, 0.0, 0.0, 0.5], crate::BlendMode::Normal),
    ]);
    assert!((55..=72).contains(&per_object[1]), "{per_object:?}");
}

#[test]
fn a_gray_group_uses_pdfjs_rec709_luma() {
    // The weights are the ones the CSS grayscale filter uses, applied to
    // the encoded values: red 54, green 182, blue 18.  pdf.js converts a
    // /CS /DeviceGray group exactly like this; MuPDF works in linear light
    // instead (129 / 220 / 69), and pdfium has no group-space rule at all.
    for (fill, expected) in [
        ([1.0, 0.0, 0.0, 1.0], 54.0),
        ([0.0, 1.0, 0.0, 1.0], 182.0),
        ([0.0, 0.0, 1.0, 1.0], 18.0),
    ] {
        let grey = render_centre(vec![DrawOp::Group {
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
            isolated: true,
            knockout: false,
            gray: true,
            ops: vec![page_rect(fill, crate::BlendMode::Normal)],
        }]);
        assert!(
            grey[..3]
                .iter()
                .all(|channel| (f32::from(*channel) - expected).abs() <= 1.0),
            "{fill:?}: {grey:?}"
        );
    }
}

#[test]
fn a_cmyk_group_combines_its_ink_passes_in_cmyk() {
    // Two marks in an isolated /CS /DeviceCMYK group: magenta
    // (0,1,0,0) then black (0,0,0,1) with /Difference.  ISO 32000-1
    // 11.3.4 complements the components before the blend:
    // |(1,0,1) - (1,1,1)| = (0,1,0), complemented back to (1,0,1) for
    // C, M and Y, and |1 - 0| = 1 for K complemented back to 0.
    let tinted = render_centre(vec![DrawOp::CmykGroup {
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
        cmy: vec![
            page_rect([1.0, 0.0, 1.0, 1.0], crate::BlendMode::Normal),
            page_rect([1.0, 1.0, 1.0, 1.0], crate::BlendMode::Difference),
        ],
        k: vec![
            page_rect([1.0, 1.0, 1.0, 1.0], crate::BlendMode::Normal),
            page_rect([0.0, 0.0, 0.0, 1.0], crate::BlendMode::Difference),
        ],
        icc: None,
        intent: 0,
        bpc: None,
    }]);
    let [r, g, b] = crate::cmyk::to_rgb(255, 0, 255, 0);
    assert_eq!(tinted[..3], [r, g, b], "{tinted:?}");
}

#[test]
fn a_cmyk_group_converts_its_tints_through_an_icc_profile() {
    let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
    else {
        return;
    };
    let profile = crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse default_cmyk");
    // The passes encode a single K tint: C/M/Y untouched (white) and K
    // fully inked (black).  The combined tint is (0, 0, 0, 1).
    let group = |icc: Option<Arc<crate::IccProfile>>| {
        render_centre(vec![DrawOp::CmykGroup {
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
            cmy: vec![page_rect([1.0, 1.0, 1.0, 1.0], crate::BlendMode::Normal)],
            k: vec![page_rect([0.0, 0.0, 0.0, 1.0], crate::BlendMode::Normal)],
            icc,
            intent: 0,
            bpc: None,
        }])
    };
    let device = group(None);
    assert_eq!(device[..3], crate::cmyk::to_rgb(0, 0, 0, 255));
    let converted = group(Some(Arc::new(crate::IccProfile::Cmyk(profile.clone()))));
    assert_eq!(converted[..3], profile.apply([0, 0, 0, 255]));
    assert_ne!(converted[..3], device[..3]);
}

#[test]
fn a_gray_group_paints_its_result_in_grey() {
    let page = page_rect([1.0, 0.0, 0.0, 1.0], crate::BlendMode::Normal);
    let blue = page_rect([0.0, 0.0, 1.0, 1.0], crate::BlendMode::Normal);
    let group = |gray: bool| DrawOp::Group {
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray,
        ops: vec![blue.clone()],
    };
    // A /CS /DeviceGray group blends in grey, so its blue mark reaches
    // the page as Rec.709 luma of blue over red: 0.0722 * 255 = 18.
    let gray = render_centre(vec![page.clone(), group(true)]);
    assert!(
        gray[..3].iter().all(|channel| (17..=19).contains(channel)),
        "{gray:?}"
    );
    // The same group without /CS keeps its colour.
    let colour = render_centre(vec![page, group(false)]);
    assert!(colour[2] > 240 && colour[0] < 16, "{colour:?}");
}

#[test]
fn a_group_composites_the_blend_in_force_at_do() {
    let red = page_rect([1.0, 0.0, 0.0, 1.0], crate::BlendMode::Normal);
    let blue = page_rect([0.0, 0.0, 1.0, 1.0], crate::BlendMode::Normal);
    // The group's /BM belongs to the group object, in force where it is
    // invoked (pdfium SetGraphicStates copies it onto the form object,
    // cpdf_streamcontentparser.cpp:628, and CompositeDIBitmap reads it at
    // cpdf_renderstatus.cpp:680,804), so it applies at the composite
    // whether or not the group is isolated.
    for isolated in [true, false] {
        let blended = render_centre(vec![
            red.clone(),
            DrawOp::Group {
                alpha: 1.0,
                blend: crate::BlendMode::Multiply,
                isolated,
                knockout: false,
                ops: vec![blue.clone()],
                gray: false,
            },
        ]);
        // Multiply(red, blue) is black.
        assert!(
            blended[..3].iter().all(|channel| *channel < 16),
            "isolated={isolated}: {blended:?}"
        );
    }

    // The content never inherits that blend: an inner /BM blends against
    // the group buffer, which starts empty, so it keeps its own colour.
    // pdfium wires the backdrop bitmap into the group device only for
    // knockout (cfx_agg_devicedriver.cpp:1513) and pdf.js documents
    // non-isolated non-knockout groups as unsupported (canvas.js:
    // 3440-3442); all three references paint the source colour here.
    let inner = render_centre(vec![
        red.clone(),
        DrawOp::Group {
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
            isolated: false,
            knockout: false,
            ops: vec![page_rect([0.0, 0.0, 1.0, 1.0], crate::BlendMode::Multiply)],
            gray: false,
        },
    ]);
    assert!(inner[2] > 240 && inner[0] < 16, "{inner:?}");

    let plain = render_centre(vec![
        red,
        DrawOp::Group {
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
            isolated: false,
            knockout: false,
            ops: vec![blue],
            gray: false,
        },
    ]);
    assert!(plain[2] > 240 && plain[0] < 16, "{plain:?}");
}

#[test]
fn a_small_knockout_group_copies_only_its_backdrop_region() {
    let small_rect = |fill: [f32; 4]| DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(Point::new(40_000_000, 40_000_000)),
            PathSegment::LineTo(Point::new(60_000_000, 40_000_000)),
            PathSegment::LineTo(Point::new(60_000_000, 60_000_000)),
            PathSegment::LineTo(Point::new(40_000_000, 60_000_000)),
            PathSegment::Close,
        ],
        bbox: Rect::new(40_000_000, 40_000_000, 60_000_000, 60_000_000),
        fill: Some(fill),
        stroke: None,
        width: 1.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: crate::BlendMode::Normal,
    };
    let list = DisplayList {
        ops: vec![
            page_rect([1.0, 0.0, 0.0, 1.0], crate::BlendMode::Normal),
            DrawOp::Group {
                alpha: 1.0,
                blend: crate::BlendMode::Normal,
                isolated: false,
                knockout: true,
                ops: vec![small_rect([0.0, 0.0, 1.0, 0.5])],
                gray: false,
            },
        ],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    // PDF y=50 is device y=50.  Inside the cropped group buffer the
    // 50% blue mark knocks out against the copied red backdrop.
    assert_eq!(pixel(50, 50), vec![127, 0, 128, 255]);
    // Outside the group's ink the page red is untouched.
    assert_eq!(pixel(10, 10), vec![255, 0, 0, 255]);
    assert_eq!(pixel(90, 90), vec![255, 0, 0, 255]);
}

#[test]
fn knockout_group_composites_children_against_the_initial_backdrop() {
    let first = page_rect([1.0, 0.0, 0.0, 0.5], crate::BlendMode::Normal);
    let second = page_rect([0.0, 0.0, 1.0, 0.5], crate::BlendMode::Normal);
    // The paper counts as painted only here, where a mark covers it:
    // the page raster starts transparent (ISO 32000-1 11.4.7).
    let knockout = render_centre(vec![
        page_rect([1.0, 1.0, 1.0, 1.0], crate::BlendMode::Normal),
        DrawOp::Group {
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
            isolated: false,
            knockout: true,
            ops: vec![first.clone(), second.clone()],
            gray: false,
        },
    ]);
    // The blue mark composites against the white backdrop, not against
    // the red mark underneath it.
    assert!(
        (120..=136).contains(&knockout[0])
            && (120..=136).contains(&knockout[1])
            && knockout[2] > 240,
        "{knockout:?}"
    );

    let normal = render_centre(vec![first, second]);
    // Without knockout the blue mark lands over the red one.
    assert!(
        (120..=136).contains(&normal[0])
            && (55..=72).contains(&normal[1])
            && (180..=200).contains(&normal[2]),
        "{normal:?}"
    );
}

#[test]
fn matte_unpremultiplies_the_soft_mask_colour() {
    let mask = |value: u8| ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![value]),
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
    let image = |colour: u8, matte: Option<Arc<Vec<f32>>>| ImageData {
        lab: false,
        mask_image: None,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![colour, colour, colour]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: Some(Arc::new(mask(128))),
        matte,
        icc: None,
        interpolate: false,
    };
    // (64 - 0) * 255 / 128 = 128; premultiplied by the 50% mask = 64.
    // Without /Matte the premultiplied value would be 32.
    let unmatted = decode_image(&image(64, Some(Arc::new(vec![0.0, 0.0, 0.0]))), 0, OFF).unwrap();
    assert_eq!(unmatted.data()[0], 64);
    assert_eq!(unmatted.data()[3], 128);

    // (200 - 127.5) * 255 / 128 + 127.5 = 272, clamped to 255 and
    // premultiplied to 128.
    let clamped = decode_image(&image(200, Some(Arc::new(vec![0.5, 0.5, 0.5]))), 0, OFF).unwrap();
    assert_eq!(clamped.data()[0], 128);
}
#[test]
fn decode_cap_downsamples_large_images_only() {
    use super::{decode_image, downsample_pixmap, ImageData};
    // A 64x64 raw gray image: each 8x8 block is a flat shade, so the
    // 8x8 downsample must reproduce the block shades exactly.
    let mut data = vec![128u8; 64 * 64];
    for (block_y, row) in data.chunks_mut(64).enumerate() {
        for (block_x, byte) in row.iter_mut().enumerate() {
            *byte = ((block_y * 8 + block_x / 8) * 7 % 255) as u8;
        }
    }
    let image = ImageData {
        lab: false,
        data: Arc::new(data),
        width: 64,
        height: 64,
        filter: crate::ImageFilter::Raw,
        bits_per_component: 8,
        color_space: crate::ImageColorSpace::Gray,
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        smask: None,
        mask_image: None,
        image_mask: false,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let capped = super::with_image_decode_cap(Some(8), || decode_image(&image, 0, OFF))
        .expect("capped decode");
    assert_eq!((capped.width(), capped.height()), (8, 8));
    // Uncapped: the full 64x64 decode.
    let full =
        super::with_image_decode_cap(None, || decode_image(&image, 0, OFF)).expect("full decode");
    assert_eq!((full.width(), full.height()), (64, 64));
    // The invariant that matters: a capped decode is the downsample of
    // the full decode (the cap sits after all compositing, so the two
    // paths see identical source pixels).
    let from_full = downsample_pixmap(&full, 8).expect("downsample");
    assert_eq!(capped.data(), from_full.data());
    assert_ne!(capped.data(), full.data());
    // Direct downsampling keeps the size cap.
    let small = downsample_pixmap(&full, 16).expect("downsample");
    assert_eq!((small.width(), small.height()), (16, 16));
}

#[test]
fn dct_decode_cap_bounds_pixmap_and_downsamples_coarse_fallback() {
    use super::{decode_image, decode_image_pixels, ImageData};
    let data = include_bytes!("../../tests/fixtures/scaled_photo_420.jpg").to_vec();
    let image = ImageData {
        lab: false,
        data: Arc::new(data),
        width: 101,
        height: 77,
        filter: crate::ImageFilter::Dct,
        bits_per_component: 8,
        color_space: crate::ImageColorSpace::Rgb,
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        smask: None,
        mask_image: None,
        image_mask: false,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let uncapped =
        with_image_decode_cap(None, || decode_image(&image, 0, OFF)).expect("uncapped decode");
    assert_eq!((uncapped.width(), uncapped.height()), (101, 77));
    // Cap at or above the full image takes no scale and keeps pixels exact.
    let full_cap =
        with_image_decode_cap(Some(101), || decode_image(&image, 0, OFF)).expect("full cap decode");
    assert_eq!((full_cap.width(), full_cap.height()), (101, 77));
    assert_eq!(full_cap.data(), uncapped.data());

    // Cap 64 fits the 1/2 IDCT (ceil(101/2) x ceil(77/2) = 51x39).
    let half =
        with_image_decode_cap(Some(64), || decode_image(&image, 0, OFF)).expect("half cap decode");
    assert_eq!((half.width(), half.height()), (51, 39));
    assert!(half.width().max(half.height()) <= 64);
    let (half_w, half_h, half_rgba) =
        with_image_decode_cap(Some(64), || decode_image_pixels(&image, 0, OFF))
            .expect("half raw decode");
    assert_eq!((half.width(), half.height()), (half_w, half_h));
    assert_eq!(half.data(), half_rgba.as_slice());

    // Cap 12 is below the 1/8 output (13x10), so the cap post-pass
    // box-downsamples the scaled decode to 12x9.
    let fallback = with_image_decode_cap(Some(12), || decode_image(&image, 0, OFF))
        .expect("fallback cap decode");
    assert_eq!((fallback.width(), fallback.height()), (12, 9));
    assert!(fallback.width().max(fallback.height()) <= 12);
}

#[test]
fn decode_budget_rejects_huge_declared_images_before_allocation() {
    use super::{decode_image, ImageData};
    // Declared 20000x20000 (1.6 GB RGBA) with a tiny data buffer: the
    // budget check must reject on dimensions alone, before the decoder
    // touches the (nonsense) data.
    let image = ImageData {
        lab: false,
        data: Arc::new(vec![0u8; 16]),
        width: 20000,
        height: 20000,
        filter: crate::ImageFilter::Raw,
        bits_per_component: 8,
        color_space: crate::ImageColorSpace::Gray,
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        smask: None,
        mask_image: None,
        image_mask: false,
        matte: None,
        icc: None,
        interpolate: false,
    };
    assert!(super::decode_image(&image, 0, OFF).is_none());
    // Same via the capped path: the budget dominates the downsample.
    assert!(super::with_image_decode_cap(Some(8), || decode_image(&image, 0, OFF)).is_none());

    // Pixel-area cap: 4096x4096 = 16.7M px (67MB RGBA passes the byte
    // check) must still be rejected before allocation.
    let image = ImageData {
        lab: false,
        mask_image: None,
        width: 4096,
        height: 4096,
        data: Arc::new(vec![0u8; 16]),
        ..image
    };
    assert!(super::decode_image(&image, 0, OFF).is_none());
}

#[test]
fn a_source_smask_scales_premultiplied_alpha() {
    let base = tiny_skia::Pixmap::from_vec(
        vec![255, 0, 0, 255, 0, 0, 128, 128],
        tiny_skia::IntSize::from_wh(2, 1).expect("size"),
    )
    .expect("pixmap");
    let mask = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 255]),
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
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255, 0, 0, 0, 0, 255]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: Some(Arc::new(mask)),
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let masked = apply_source_smask(&base, &image).expect("mask applies");
    // Mask 0 clears the pixel, mask 255 keeps it (premultiplied).
    assert_eq!(masked.pixels()[0].alpha(), 0);
    assert_eq!(masked.pixels()[0].red(), 0);
    assert_eq!(masked.pixels()[1].alpha(), 128);
    assert_eq!(masked.pixels()[1].blue(), 128);
}

#[test]
fn a_mask_alpha_pixmap_puts_the_gray_in_alpha() {
    let mask = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 200]),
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
    let image = ImageData {
        lab: false,
        width: 2,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0, 0, 0, 0, 0, 0]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: Some(Arc::new(mask)),
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let alpha = mask_alpha_pixmap(&image).expect("mask");
    // DestinationIn reads the alpha, so the gray moves there and the
    // colour is cleared.
    assert_eq!(alpha.pixels()[0].alpha(), 0);
    assert_eq!(alpha.pixels()[1].alpha(), 200);
    assert_eq!(alpha.pixels()[1].red(), 0);
}

/// A rotated image is placed by the matrix alone.  The sub-pixel snap
/// must measure the whole image: measuring the unit square made a
/// 100x100 image drawn 40 px wide look 0.4 px wide, and the snap then
/// inflated it by 2.5x (a Type3 CharProc icon drawn 12.65 px came out
/// 67 px, covering the plot bar behind it).
#[test]
fn a_rotated_image_keeps_its_device_size() {
    let image = ImageData {
        lab: false,
        width: 100,
        height: 100,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0; 100 * 100 * 3]),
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
    let list = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 200_000_000, 200_000_000),
            image: Arc::new(image),
            // Unit square -> device (60..100, 100..140): 40x40, rotated.
            matrix: [0.0, -40.0, 40.0, 0.0, 60.0, 140.0],
            tint: None,
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 200.0,
        height: 200.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).unwrap();
    let inked = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset] < 128
    };
    let mut min_x = usize::MAX;
    let mut max_x = 0;
    let mut min_y = usize::MAX;
    let mut max_y = 0;
    for y in 0..pixmap.height() as usize {
        for x in 0..pixmap.width() as usize {
            if inked(x, y) {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    assert!(
        (60..=61).contains(&min_x),
        "{min_x}..{max_x} x {min_y}..{max_y}"
    );
    assert!(
        (38..=41).contains(&(max_x - min_x)),
        "{min_x}..{max_x} x {min_y}..{max_y}"
    );
    assert!(
        (60..=61).contains(&min_y),
        "{min_x}..{max_x} x {min_y}..{max_y}"
    );
    assert!(
        (38..=41).contains(&(max_y - min_y)),
        "{min_x}..{max_x} x {min_y}..{max_y}"
    );
}

#[test]
fn glyph_mask_blit_matches_a_tinted_pixmap() {
    let mut builder = PathBuilder::new();
    builder.move_to(3.0, 5.0);
    builder.line_to(29.0, 4.0);
    builder.cubic_to(36.0, 12.0, 33.0, 28.0, 24.0, 31.0);
    builder.quad_to(12.0, 35.0, 4.0, 24.0);
    builder.close();
    let path = builder.finish().unwrap();
    let width = 40u32;
    let height = 40u32;
    let mut mask = Mask::new(width, height).unwrap();
    mask.fill_path_exact_aa(&path, FillRule::Winding, true, Transform::identity());
    let fills = [
        [0.0f32, 0.0, 0.0, 1.0],
        [0.8, 0.2, 0.1, 0.6],
        [0.5, 0.5, 0.5, 1.0],
    ];
    let backgrounds = [
        [1.0f32, 1.0, 1.0, 1.0],
        [0.0, 0.2, 0.7, 1.0],
        [0.3, 0.1, 0.0, 0.4],
    ];
    for fill in fills {
        let mut tinted = Pixmap::new(width, height).unwrap();
        let mut paint = Paint::default();
        paint.set_color(color_from(fill));
        paint.blend_mode = tiny_skia::BlendMode::SourceOver;
        paint.anti_alias = true;
        tinted.as_mut().fill_path_exact_aa(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        let mut outer_builder = PathBuilder::new();
        outer_builder.move_to(4.0, 6.0);
        outer_builder.line_to(55.0, 4.0);
        outer_builder.quad_to(60.0, 34.0, 48.0, 59.0);
        outer_builder.line_to(10.0, 56.0);
        outer_builder.close();
        let outer_path = outer_builder.finish().unwrap();
        let mut outer_mask = Mask::new(64, 64).unwrap();
        outer_mask.fill_path_exact_aa(&outer_path, FillRule::Winding, true, Transform::identity());
        for (background, outer) in backgrounds
            .iter()
            .flat_map(|background| [(*background, None), (*background, Some(&outer_mask))])
        {
            let mut old = Pixmap::new(64, 64).unwrap();
            old.fill(
                tiny_skia::Color::from_rgba(
                    background[0],
                    background[1],
                    background[2],
                    background[3],
                )
                .unwrap(),
            );
            old.as_mut().draw_pixmap(
                7,
                9,
                tinted.as_ref(),
                &PixmapPaint {
                    opacity: 1.0,
                    blend_mode: tiny_skia::BlendMode::SourceOver,
                    quality: tiny_skia::FilterQuality::Nearest,
                },
                Transform::identity(),
                outer,
            );
            let mut new = old.clone();
            for pixel in new.pixels_mut() {
                *pixel = PremultipliedColorU8::TRANSPARENT;
            }
            new.fill(
                tiny_skia::Color::from_rgba(
                    background[0],
                    background[1],
                    background[2],
                    background[3],
                )
                .unwrap(),
            );
            let mut new_mut = new.as_mut();
            blit_glyph_mask(
                &mut new_mut,
                mask.data(),
                mask.width(),
                mask.height(),
                0,
                0,
                7,
                9,
                fill,
                outer,
            );
            let old_data = old.data();
            let new_data = new.data();
            let mut max_diff = 0u8;
            for (a, b) in old_data.chunks_exact(4).zip(new_data.chunks_exact(4)) {
                for channel in 0..4 {
                    max_diff = max_diff.max(a[channel].abs_diff(b[channel]));
                }
            }
            assert!(
                max_diff <= 1,
                "fill {fill:?} background {background:?} outer={}: max diff {max_diff}",
                outer.is_some()
            );
        }
    }
}

#[test]
fn jbig2_image_mask_uses_mask_polarity_and_decode() {
    let data = include_bytes!("../../tests/fixtures/jbig2-generic-template0.jbig2");
    let settings = hayro_jbig2::DecodeSettings::default();
    let file = hayro_jbig2::File::new(data, &settings).expect("jbig2 fixture");
    let page = file.page(0).expect("jbig2 page");
    let (width, height) = (page.width(), page.height());
    // Embedded streams have no 13-byte file header (8-byte ID + flags +
    // page count); the file header is only for the dimension lookup here.
    let embedded = &data[13..];
    let image = |image_mask: bool, decode: Option<Vec<f32>>| ImageData {
        lab: false,
        width,
        height,
        bits_per_component: 1,
        color_space: crate::ImageColorSpace::Gray,
        filter: ImageFilter::Jbig2 { globals: None },
        data: Arc::new(embedded.to_vec()),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: decode.map(Arc::new),
        image_mask,
        smask: None,
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let (_, _, gray) = decode_jbig2_image_rgba(&image(false, None), None).expect("gray");
    let (_, _, mask) = decode_jbig2_image_rgba(&image(true, None), None).expect("mask");
    let (_, _, inverted) =
        decode_jbig2_image_rgba(&image(true, Some(vec![1.0, 0.0])), None).expect("inverted");
    let pixels = width as usize * height as usize;
    assert_eq!(gray.len(), pixels * 4);
    assert_eq!(mask.len(), pixels * 4);
    let mut painted = 0usize;
    for index in 0..pixels {
        let value = gray[index * 4];
        assert_eq!(gray[index * 4 + 3], 255);
        let expected = if value == 0 { 255 } else { 0 };
        let alpha = mask[index * 4 + 3];
        assert_eq!(alpha, expected, "pixel {index} gray={value}");
        assert_eq!(&mask[index * 4..index * 4 + 3], &[255, 255, 255]);
        assert_eq!(inverted[index * 4 + 3], 255 - alpha);
        painted += usize::from(alpha != 0);
    }
    assert!(
        painted > 0 && painted < pixels,
        "fixture must have both states"
    );
}

#[test]
fn tile_render_keeps_one_to_one_page_image_unresampled() {
    let (width, height) = (134u32, 14u32);
    let page_box = torcular_layout::PageBox {
        media: Rect::new(0, 0, 100_500_000, 10_500_000),
        crop: Rect::new(0, 0, 100_500_000, 10_500_000),
        rotate: 0,
        user_unit_micro: 1_000_000,
    };
    let viewport = torcular_display::Viewport::from_page_box(&page_box, 96.0);
    assert_eq!(
        (viewport.pixel_width(), viewport.pixel_height()),
        (width, height)
    );
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            data.extend_from_slice(&[(x * 3) as u8, (y * 11) as u8, ((x + y) * 5) as u8]);
        }
    }
    let image = ImageData {
        lab: false,
        width,
        height,
        bits_per_component: 8,
        color_space: crate::ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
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
    let list = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 100_500_000, 10_500_000),
            image: Arc::new(image),
            matrix: [100.5, 0.0, 0.0, 10.5, 0.0, 0.0],
            tint: None,
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: torcular_display::BlendMode::Normal,
        }],
    };
    let full = crate::render(&list, &viewport).expect("full render");
    let tile = crate::render_tile(&list, &viewport, 0, 0, width, height).expect("tile");
    assert_eq!(full.data(), tile.data());
}

fn layer_test_rect(
    left: f32,
    bottom: f32,
    right: f32,
    top: f32,
    fill: [f32; 4],
    rect_aa: bool,
) -> DrawOp {
    let coordinate = |value: f32| (value * 1_000_000.0) as i64;
    let point = |x: f32, y: f32| Point::new(coordinate(x), coordinate(y));
    DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(point(left, bottom)),
            PathSegment::LineTo(point(right, bottom)),
            PathSegment::LineTo(point(right, top)),
            PathSegment::LineTo(point(left, top)),
            PathSegment::Close,
        ],
        bbox: Rect::new(
            coordinate(left),
            coordinate(bottom),
            coordinate(right),
            coordinate(top),
        ),
        fill: Some(fill),
        stroke: None,
        width: 1.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa,
        blend: crate::BlendMode::Normal,
    }
}

fn assert_layer_crop_matches_full(ops: Vec<DrawOp>, viewport: &Viewport, label: &str) {
    let list = DisplayList { ops };
    let cropped = render(&list, viewport).expect("cropped render");
    let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
    assert_eq!(
        (cropped.width(), cropped.height()),
        (full.width(), full.height()),
        "{label}"
    );
    let width = cropped.width() as usize;
    let mut diffs = 0usize;
    let mut first = None;
    for (index, (&a, &b)) in cropped.data().iter().zip(full.data().iter()).enumerate() {
        if a != b {
            diffs += 1;
            first.get_or_insert(index / 4);
        }
    }
    if let Some(pixel) = first {
        let x = pixel % width;
        let y = pixel / width;
        let offset = pixel * 4;
        panic!(
            "{label}: {diffs} differing bytes, first at ({x},{y}): cropped={:?} full={:?}",
            &cropped.data()[offset..offset + 4],
            &full.data()[offset..offset + 4]
        );
    }
}

fn soft_mask_test_op(
    mask_ops: Vec<DrawOp>,
    luminance: bool,
    backdrop: Option<[f32; 4]>,
    transfer: Option<Arc<[u8; 256]>>,
    ops: Vec<DrawOp>,
) -> DrawOp {
    DrawOp::SoftMask {
        mask: Arc::new(DisplayList { ops: mask_ops }),
        luminance,
        blend: crate::BlendMode::Normal,
        transfer,
        backdrop,
        ops,
    }
}

#[test]
fn cropped_soft_mask_layers_match_full_canvas_across_transforms() {
    let target = vec![
        layer_test_rect(30.25, 35.4, 55.6, 62.7, [0.9, 0.1, 0.2, 0.8], true),
        layer_test_rect(20.5, 20.1, 40.75, 40.3, [0.2, 0.7, 0.4, 0.55], true),
    ];
    let mask = vec![
        layer_test_rect(28.0, 30.0, 52.25, 66.5, [0.8, 0.8, 0.8, 0.85], true),
        layer_test_rect(32.5, 38.75, 48.25, 58.1, [0.4, 0.4, 0.4, 0.7], true),
        // Outside the target region: culled from the cropped mask canvas.
        layer_test_rect(80.0, 70.0, 96.0, 94.0, [0.1, 0.1, 0.1, 1.0], true),
    ];
    let mut transfer = [0u8; 256];
    for (index, value) in transfer.iter_mut().enumerate() {
        *value = ((index as f32 * 0.82) + 12.0).round() as u8;
    }
    let ops = vec![
        layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.85, 0.9, 1.0, 1.0], false),
        soft_mask_test_op(
            mask.clone(),
            true,
            Some([0.5, 0.5, 0.5, 1.0]),
            Some(Arc::new(transfer)),
            target.clone(),
        ),
        soft_mask_test_op(mask, false, None, None, target),
    ];
    let cases = [
        ("identity", 100.0, 100.0, 1.0, 0),
        ("scaled", 80.0, 60.0, 1.5, 0),
        ("rotated 90", 100.0, 80.0, 1.25, 90),
        ("rotated 270", 70.0, 100.0, 0.9, 270),
    ];
    for (label, width, height, scale, rotate) in cases {
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width,
            height,
            scale,
            rotate,
        };
        assert_layer_crop_matches_full(ops.clone(), &viewport, label);
    }
}

#[test]
fn cropped_soft_mask_inside_clip_and_nested_groups_matches_full() {
    let clip_segments = vec![
        PathSegment::MoveTo(Point::new(12_000_000, 18_000_000)),
        PathSegment::LineTo(Point::new(74_000_000, 12_000_000)),
        PathSegment::LineTo(Point::new(82_000_000, 68_000_000)),
        PathSegment::LineTo(Point::new(20_000_000, 82_000_000)),
        PathSegment::Close,
    ];
    let clip_bbox = Rect::new(12_000_000, 12_000_000, 82_000_000, 82_000_000);
    let inner_group = DrawOp::Group {
        alpha: 0.85,
        blend: crate::BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![
            layer_test_rect(26.0, 28.0, 48.0, 52.0, [1.0, 0.2, 0.2, 0.9], true),
            layer_test_rect(34.5, 36.5, 62.5, 60.25, [0.1, 0.2, 1.0, 0.7], true),
        ],
    };
    let masked = soft_mask_test_op(
        vec![layer_test_rect(
            24.0,
            25.0,
            60.0,
            55.5,
            [0.75, 0.75, 0.75, 0.9],
            true,
        )],
        true,
        Some([0.35, 0.35, 0.35, 1.0]),
        None,
        vec![inner_group],
    );
    let knockout_group = DrawOp::Group {
        alpha: 0.9,
        blend: crate::BlendMode::Multiply,
        isolated: false,
        knockout: true,
        gray: false,
        ops: vec![
            masked,
            layer_test_rect(40.0, 42.0, 68.0, 66.0, [0.2, 0.9, 0.3, 0.6], true),
        ],
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.95, 0.85, 0.75, 1.0], false),
            DrawOp::Clip {
                bbox: clip_bbox,
                segments: clip_segments.into(),
                even_odd: false,
                stroke: None,
                ops: vec![knockout_group],
            },
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 90.0,
            height: 110.0,
            scale: 1.3,
            rotate: 90,
        },
    ];
    for viewport in &viewports {
        let cropped = render(&list, viewport).expect("cropped render");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
        assert_eq!(cropped.data(), full.data());
    }
}

#[test]
fn cropped_soft_mask_inside_tiling_cells_matches_full() {
    let cell = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 20.0, 20.0, [0.9, 0.9, 0.7, 1.0], false),
            soft_mask_test_op(
                vec![layer_test_rect(
                    2.5,
                    3.0,
                    17.25,
                    18.0,
                    [0.8, 0.8, 0.8, 1.0],
                    true,
                )],
                true,
                Some([0.25, 0.25, 0.25, 1.0]),
                None,
                vec![layer_test_rect(
                    4.25,
                    5.5,
                    15.75,
                    16.25,
                    [0.9, 0.15, 0.1, 0.85],
                    true,
                )],
            ),
        ],
    };
    let pattern = crate::TilingPatternData {
        cell: Arc::new(cell),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bbox: [0.0, 0.0, 20.0, 20.0],
        x_step: 20.0,
        y_step: 20.0,
        colored: true,
    };
    let list = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(0, 0, 60_000_000, 40_000_000),
            pattern: Arc::new(pattern),
            tint: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 80.0,
            scale: 1.25,
            rotate: 90,
        },
    ];
    for viewport in &viewports {
        let cropped = render(&list, viewport).expect("cropped render");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
        assert_eq!(cropped.data(), full.data());
    }
}

fn test_stencil_image() -> ImageData {
    ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 1,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![0b1010_1010; 8]),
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
    }
}

#[test]
fn cropped_stencil_mask_layers_match_full_canvas() {
    let stencil = DrawOp::StencilMask {
        mask: Arc::new(test_stencil_image()),
        matrix: [24.0, 0.0, 0.0, 24.0, 28.0, 30.0],
        bbox: Rect::new(28_000_000, 30_000_000, 52_000_000, 54_000_000),
        alpha: 0.8,
        blend: crate::BlendMode::Multiply,
        ops: vec![
            layer_test_rect(20.0, 22.0, 58.0, 60.0, [0.2, 0.85, 0.3, 0.9], true),
            layer_test_rect(30.25, 33.75, 49.5, 51.2, [0.8, 0.2, 0.6, 0.7], true),
            DrawOp::Shading {
                bbox: Rect::new(24_000_000, 26_000_000, 56_000_000, 58_000_000),
                shading: Arc::new(crate::ShadingData {
                    matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    kind: crate::ShadingKind::Axial {
                        start: [24_000_000.0, 42_000_000.0],
                        end: [56_000_000.0, 42_000_000.0],
                    },
                    stops: vec![(0.0, [1.0, 0.2, 0.1, 0.8]), (1.0, [0.1, 0.2, 1.0, 0.8])],
                    extend: [true, true],
                    background: None,
                    bbox: None,
                    cmyk_stops: None,
                    cmyk_background: None,
                    cmyk_pixels: None,
                    source: None,
                    icc: None,
                }),
                flip_y: false,
                alpha: 0.7,
                blend: crate::BlendMode::Normal,
            },
        ],
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.9, 0.8, 0.95, 1.0], false),
            stencil,
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 75.0,
            scale: 1.2,
            rotate: 180,
        },
    ];
    for viewport in &viewports {
        let cropped = render(&list, viewport).expect("cropped render");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
        assert_eq!(cropped.data(), full.data());
    }
}

#[test]
fn sampled_shading_borrows_its_texture() {
    let pixels = Arc::new(vec![
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ]);
    let list = DisplayList {
        ops: vec![DrawOp::Shading {
            bbox: Rect::new(20_000_000, 20_000_000, 60_000_000, 60_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Sampled {
                    bounds: Rect::new(20_000_000, 20_000_000, 60_000_000, 60_000_000),
                    clip: None,
                    background: None,
                    width: 2,
                    height: 2,
                    bottom_up: false,
                    pixels,
                },
                stops: Vec::new(),
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            alpha: 1.0,
            flip_y: false,
            blend: crate::BlendMode::Normal,
        }],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let pixmap = render(&list, &viewport).expect("sampled shading render");
    let pixel = |x: usize, y: usize| {
        let offset = (y * pixmap.width() as usize + x) * 4;
        pixmap.data()[offset..offset + 4].to_vec()
    };
    let top_left = pixel(30, 50);
    let top_right = pixel(50, 50);
    let bottom_left = pixel(30, 70);
    let bottom_right = pixel(50, 70);
    assert!(
        top_left[0] > 200 && top_left[1] < 40 && top_left[2] < 40,
        "{top_left:?}"
    );
    assert!(top_right[1] > 200 && top_right[0] < 40, "{top_right:?}");
    assert!(
        bottom_left[2] > 200 && bottom_left[0] < 40,
        "{bottom_left:?}"
    );
    assert!(
        bottom_right[..3].iter().all(|channel| *channel > 200),
        "{bottom_right:?}"
    );
    assert_eq!(pixel(5, 5), vec![255, 255, 255, 255]);
}

#[test]
fn cropped_general_clip_mask_layers_match_full_canvas() {
    let outer_diamond = vec![
        PathSegment::MoveTo(Point::new(50_000_000, 4_000_000)),
        PathSegment::LineTo(Point::new(96_000_000, 50_000_000)),
        PathSegment::LineTo(Point::new(50_000_000, 96_000_000)),
        PathSegment::LineTo(Point::new(4_000_000, 50_000_000)),
        PathSegment::Close,
    ];
    let inner_path = vec![
        PathSegment::MoveTo(Point::new(20_250_000, 24_750_000)),
        PathSegment::LineTo(Point::new(74_500_000, 18_125_000)),
        PathSegment::LineTo(Point::new(68_750_000, 72_500_000)),
        PathSegment::LineTo(Point::new(25_500_000, 78_250_000)),
        PathSegment::Close,
    ];
    let content = vec![
        layer_test_rect(10.0, 12.0, 88.0, 86.0, [0.9, 0.2, 0.2, 0.85], true),
        DrawOp::Shading {
            bbox: Rect::new(24_000_000, 26_000_000, 62_000_000, 66_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [24_000_000.0, 46_000_000.0],
                    end: [62_000_000.0, 46_000_000.0],
                },
                stops: vec![(0.0, [0.2, 0.9, 0.3, 0.7]), (1.0, [0.9, 0.3, 0.2, 0.7])],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 0.8,
            blend: crate::BlendMode::Normal,
        },
        DrawOp::Path {
            segments: inner_path.clone(),
            bbox: Rect::new(18_125_000, 18_125_000, 74_500_000, 78_250_000),
            fill: Some([0.1, 0.7, 0.3, 0.75]),
            stroke: Some(Box::new([0.2, 0.2, 0.9, 0.8])),
            width: 3.25,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: true,
            blend: crate::BlendMode::Multiply,
        },
    ];
    let inner_non_rect = DrawOp::Clip {
        bbox: Rect::new(18_125_000, 18_125_000, 74_500_000, 78_250_000),
        segments: inner_path.into(),
        even_odd: true,
        stroke: None,
        ops: content.clone(),
    };
    let inner_rect = DrawOp::Clip {
        bbox: Rect::new(28_000_000, 30_000_000, 62_000_000, 64_000_000),
        segments: Vec::new().into(),
        even_odd: false,
        stroke: None,
        ops: content,
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.8, 0.9, 0.85, 1.0], false),
            DrawOp::Clip {
                bbox: Rect::new(4_000_000, 4_000_000, 96_000_000, 96_000_000),
                segments: outer_diamond.into(),
                even_odd: false,
                stroke: None,
                ops: vec![inner_non_rect, inner_rect],
            },
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 80.0,
            scale: 1.5,
            rotate: 90,
        },
    ];
    for viewport in &viewports {
        let cropped = render(&list, viewport).expect("cropped render");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
        assert_eq!(cropped.data(), full.data());
    }
}

#[test]
fn cropped_stroke_clip_mask_layers_match_full_canvas() {
    let segments = vec![
        PathSegment::MoveTo(Point::new(22_000_000, 18_000_000)),
        PathSegment::LineTo(Point::new(74_000_000, 28_000_000)),
        PathSegment::LineTo(Point::new(66_000_000, 78_000_000)),
        PathSegment::LineTo(Point::new(26_000_000, 70_000_000)),
        PathSegment::Close,
    ];
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.9, 0.85, 0.8, 1.0], false),
            DrawOp::Clip {
                bbox: Rect::new(22_000_000, 18_000_000, 74_000_000, 78_000_000),
                segments: segments.into(),
                even_odd: false,
                stroke: Some(Arc::new(crate::ClipStroke {
                    width: 7.5,
                    style: None,
                })),
                ops: vec![
                    layer_test_rect(10.0, 10.0, 90.0, 90.0, [0.1, 0.3, 0.9, 0.8], true),
                    layer_test_rect(30.25, 35.5, 65.75, 70.25, [0.9, 0.4, 0.1, 0.65], true),
                ],
            },
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 90.0,
            height: 110.0,
            scale: 1.2,
            rotate: 270,
        },
    ];
    for viewport in &viewports {
        let cropped = render(&list, viewport).expect("cropped render");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
        assert_eq!(cropped.data(), full.data());
    }
}

#[test]
fn soft_mask_with_shading_image_and_pattern_matches_full_canvas() {
    let image = ImageData {
        lab: false,
        width: 2,
        height: 2,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
        ]),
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
        interpolate: true,
    };
    let pattern = crate::TilingPatternData {
        cell: Arc::new(DisplayList {
            ops: vec![layer_test_rect(
                0.0,
                0.0,
                10.0,
                10.0,
                [0.4, 0.9, 0.2, 1.0],
                true,
            )],
        }),
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bbox: [0.0, 0.0, 10.0, 10.0],
        x_step: 10.0,
        y_step: 10.0,
        colored: true,
    };
    let target = vec![
        DrawOp::Image {
            bbox: Rect::new(24_000_000, 26_000_000, 54_000_000, 58_000_000),
            image: Arc::new(image),
            matrix: [30.0, 2.0, -2.0, 32.0, 24.0, 26.0],
            tint: None,
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 0.9,
            blend: crate::BlendMode::Normal,
        },
        DrawOp::Shading {
            bbox: Rect::new(22_000_000, 22_000_000, 62_000_000, 62_000_000),
            shading: Arc::new(crate::ShadingData {
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                kind: crate::ShadingKind::Axial {
                    start: [0.0, 44_000_000.0],
                    end: [80_000_000.0, 44_000_000.0],
                },
                stops: vec![
                    (0.0, [1.0, 0.2, 0.1, 0.8]),
                    (0.5, [0.1, 0.9, 0.3, 0.8]),
                    (1.0, [0.2, 0.1, 1.0, 0.8]),
                ],
                extend: [true, true],
                background: None,
                bbox: None,
                cmyk_stops: None,
                cmyk_background: None,
                cmyk_pixels: None,
                source: None,
                icc: None,
            }),
            flip_y: false,
            alpha: 0.8,
            blend: crate::BlendMode::Normal,
        },
        DrawOp::TilingPattern {
            bbox: Rect::new(28_000_000, 28_000_000, 68_000_000, 68_000_000),
            pattern: Arc::new(pattern),
            tint: None,
            alpha: 0.5,
            blend: crate::BlendMode::Normal,
        },
    ];
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.95, 0.95, 0.9, 1.0], false),
            soft_mask_test_op(
                vec![layer_test_rect(
                    18.5,
                    19.25,
                    72.75,
                    71.5,
                    [0.7, 0.7, 0.7, 0.9],
                    true,
                )],
                true,
                Some([0.4, 0.4, 0.4, 1.0]),
                None,
                target,
            ),
        ],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let cropped = render(&list, &viewport).expect("cropped render");
    let full = with_full_canvas_layers(|| render(&list, &viewport).expect("full render"));
    if cropped.data() != full.data() {
        let width = cropped.width() as usize;
        let diffs = cropped
            .data()
            .iter()
            .zip(full.data())
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .count();
        let first = cropped
            .data()
            .iter()
            .zip(full.data())
            .enumerate()
            .find(|(_, (a, b))| a != b)
            .map(|(i, _)| (i % 4, i / 4 % width, i / 4 / width))
            .unwrap();
        panic!(
            "{diffs} bytes differ; first channel {} at ({}, {})",
            first.0, first.1, first.2
        );
    }
}

#[test]
fn layer_regions_crop_small_targets_and_fallback_for_unknown_bboxes() {
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let transform = skia_transform(viewport.transform());
    let target = layer_test_rect(30.0, 35.0, 55.0, 60.0, [1.0, 0.0, 0.0, 1.0], true);
    let region =
        ops_device_region(&[target.clone()], transform, 100, 100, None).expect("known bbox");
    assert!(region.0 >= 0 && region.1 >= 0, "{region:?}");
    assert!(region.2 < 50 && region.3 < 50, "{region:?}");
    let bounded = bounded_layer_region(region, 100, 100);
    assert_eq!(bounded, region, "small layers keep their cropped region");

    let unknown = DrawOp::Path {
        segments: Vec::new(),
        bbox: Rect::ZERO,
        fill: Some([1.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 1.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: crate::BlendMode::Normal,
    };
    assert!(ops_device_region(&[unknown], transform, 100, 100, None).is_none());
    assert!(group_device_bounds(&[target.clone()], transform, 100, 100, None).is_some());
    let group = DrawOp::Group {
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![target.clone()],
    };
    let nested =
        group_device_bounds(&[group], transform, 100, 100, None).expect("nested group bounds");
    assert_eq!(nested, bounded_layer_region(region, 100, 100));

    let clip = DeviceClip {
        x: 38.0,
        y: 42.0,
        width: 10.0,
        height: 9.0,
    };
    let clipped =
        ops_device_region(&[target], transform, 100, 100, Some(clip)).expect("clipped region");
    assert!(clipped.0 >= 38 && clipped.1 >= 42, "{clipped:?}");
    assert!(clipped.0 + clipped.2 as i32 <= 48, "{clipped:?}");
    assert!(clipped.1 + clipped.3 as i32 <= 51, "{clipped:?}");
}

#[test]
fn cropped_layers_in_bands_match_serial_render() {
    let soft = soft_mask_test_op(
        vec![layer_test_rect(
            12.0,
            18.0,
            74.0,
            86.0,
            [0.75, 0.75, 0.75, 0.9],
            true,
        )],
        true,
        Some([0.5, 0.5, 0.5, 1.0]),
        None,
        vec![layer_test_rect(
            20.25,
            22.5,
            62.75,
            78.25,
            [0.9, 0.15, 0.2, 0.8],
            true,
        )],
    );
    let knockout = DrawOp::Group {
        alpha: 0.85,
        blend: crate::BlendMode::Normal,
        isolated: false,
        knockout: true,
        gray: false,
        ops: vec![
            layer_test_rect(30.0, 30.0, 52.0, 55.0, [1.0, 0.9, 0.1, 0.7], true),
            layer_test_rect(38.0, 42.0, 68.0, 72.0, [0.1, 0.4, 0.95, 0.7], true),
        ],
    };
    let stencil = DrawOp::StencilMask {
        mask: Arc::new(test_stencil_image()),
        matrix: [36.0, 0.0, 0.0, 30.0, 16.0, 14.0],
        bbox: Rect::new(16_000_000, 14_000_000, 52_000_000, 44_000_000),
        alpha: 0.75,
        blend: crate::BlendMode::Normal,
        ops: vec![layer_test_rect(
            8.0,
            6.0,
            82.0,
            76.0,
            [0.2, 0.8, 0.3, 0.7],
            true,
        )],
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.95, 0.92, 0.88, 1.0], false),
            soft,
            knockout,
            stencil,
            DrawOp::Clip {
                bbox: Rect::new(18_000_000, 20_000_000, 78_000_000, 84_000_000),
                segments: vec![
                    PathSegment::MoveTo(Point::new(22_000_000, 24_000_000)),
                    PathSegment::LineTo(Point::new(76_000_000, 28_000_000)),
                    PathSegment::LineTo(Point::new(70_000_000, 80_000_000)),
                    PathSegment::LineTo(Point::new(24_000_000, 76_000_000)),
                    PathSegment::Close,
                ]
                .into(),
                even_odd: false,
                stroke: None,
                ops: vec![
                    layer_test_rect(10.0, 10.0, 90.0, 90.0, [0.7, 0.2, 0.8, 0.55], true),
                    layer_test_rect(32.5, 36.25, 66.75, 70.5, [0.15, 0.75, 0.85, 0.65], true),
                ],
            },
        ],
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let serial = render(&list, &viewport).expect("serial render");
    let mut scratch = Pixmap::new(100, 100).expect("scratch");
    let mut output = Pixmap::new(100, 100).expect("output");
    for (y, rows) in [(0, 17), (17, 23), (40, 35), (75, 25)] {
        render_band_into(&mut scratch, &mut output, &list, &viewport, y, rows)
            .expect("band render");
    }
    let banded = flatten_over_white(output).expect("flatten");
    assert_eq!(banded.data(), serial.data());
}

#[test]
fn cropped_soft_mask_with_exempt_image_matches_full_canvas() {
    let gray_mask = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![160]),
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
    let image = ImageData {
        lab: false,
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![255, 80, 20]),
        palette: None,
        cmyk_palette: None,
        cmyk_palette_icc: None,
        palette_icc: None,
        palette_src: None,
        mask_ranges: None,
        decode: None,
        image_mask: false,
        smask: Some(Arc::new(gray_mask)),
        mask_image: None,
        matte: None,
        icc: None,
        interpolate: false,
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.9, 0.9, 0.95, 1.0], false),
            soft_mask_test_op(
                vec![layer_test_rect(
                    18.0,
                    20.0,
                    42.0,
                    48.0,
                    [0.7, 0.7, 0.7, 0.9],
                    true,
                )],
                true,
                Some([0.4, 0.4, 0.4, 1.0]),
                None,
                vec![
                    DrawOp::Image {
                        bbox: Rect::new(62_000_000, 55_000_000, 82_000_000, 78_000_000),
                        image: Arc::new(image),
                        matrix: [20.0, 0.0, 0.0, 23.0, 62.0, 55.0],
                        tint: None,
                        ink: None,
                        intent: 0,
                        bpc: None,
                        alpha: 0.9,
                        blend: crate::BlendMode::Normal,
                    },
                    layer_test_rect(20.25, 22.5, 40.75, 45.25, [0.15, 0.55, 0.8, 0.8], true),
                ],
            ),
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 80.0,
            scale: 1.1,
            rotate: 180,
        },
    ];
    for viewport in &viewports {
        let cropped = render(&list, viewport).expect("cropped render");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full render"));
        assert_eq!(cropped.data(), full.data());
    }
}

#[test]
fn axial_and_radial_shadings_reuse_scratch_without_stale_pixels() {
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 80.0,
        height: 80.0,
        scale: 1.0,
        rotate: 0,
    };
    let shading = |kind: crate::ShadingKind, bbox: Rect, extend: [bool; 2]| DrawOp::Shading {
        bbox,
        shading: Arc::new(crate::ShadingData {
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            kind,
            stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
            extend,
            background: None,
            bbox: None,
            cmyk_stops: None,
            cmyk_background: None,
            cmyk_pixels: None,
            source: None,
            icc: None,
        }),
        flip_y: false,
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
    };
    let full = DisplayList {
        ops: vec![shading(
            crate::ShadingKind::Axial {
                start: [0.0, 40_000_000.0],
                end: [80_000_000.0, 40_000_000.0],
            },
            Rect::new(0, 0, 80_000_000, 80_000_000),
            [true, true],
        )],
    };
    let filled = render(&full, &viewport).expect("full axial shading");
    let filled_left = (40 * filled.width() as usize + 10) * 4;
    assert!(filled.data()[filled_left] > filled.data()[filled_left + 2]);

    let partial = DisplayList {
        ops: vec![shading(
            crate::ShadingKind::Radial {
                start: [40_000_000.0, 40_000_000.0],
                start_radius: 0.0,
                end: [40_000_000.0, 40_000_000.0],
                end_radius: 15_000_000.0,
            },
            Rect::new(20_000_000, 20_000_000, 60_000_000, 60_000_000),
            [false, false],
        )],
    };
    let first = render(&partial, &viewport).expect("radial shading");
    let second = render(&partial, &viewport).expect("reused radial shading");
    assert_eq!(first.data(), second.data());
    let pixel = |x: usize, y: usize| {
        let offset = (y * first.width() as usize + x) * 4;
        first.data()[offset..offset + 4].to_vec()
    };
    assert_eq!(pixel(5, 40), vec![255, 255, 255, 255]);
    assert_eq!(pixel(25, 25), vec![255, 255, 255, 255]);
    let centre = pixel(40, 40);
    assert!(centre[0] > 200 && centre[2] < 40, "{centre:?}");
    let edge = pixel(52, 40);
    assert!(edge[2] > edge[0], "{edge:?}");
}

#[test]
fn tinted_images_reuse_scratch_without_stale_pixels() {
    let image = |width: u32, height: u32| ImageData {
        lab: false,
        width,
        height,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(vec![200u8; width as usize * height as usize * 3]),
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
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 60.0,
        height: 60.0,
        scale: 1.0,
        rotate: 0,
    };
    let large = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(0, 0, 40_000_000, 40_000_000),
            image: Arc::new(image(8, 8)),
            matrix: [40.0, 0.0, 0.0, 40.0, 0.0, 0.0],
            tint: Some([1.0, 0.0, 0.0, 1.0]),
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    render(&large, &viewport).expect("large tinted image");
    let small = DisplayList {
        ops: vec![DrawOp::Image {
            bbox: Rect::new(25_000_000, 25_000_000, 35_000_000, 35_000_000),
            image: Arc::new(image(4, 4)),
            matrix: [10.0, 0.0, 0.0, 10.0, 25.0, 25.0],
            tint: Some([0.0, 0.0, 1.0, 1.0]),
            ink: None,
            intent: 0,
            bpc: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let first = render(&small, &viewport).expect("small tinted image");
    let second = render(&small, &viewport).expect("reused tinted image");
    assert_eq!(first.data(), second.data());
    let pixel = |x: usize, y: usize| {
        let offset = (y * first.width() as usize + x) * 4;
        first.data()[offset..offset + 4].to_vec()
    };
    assert_eq!(pixel(5, 5), vec![255, 255, 255, 255]);
    assert_eq!(pixel(30, 30), vec![0, 0, 255, 255]);
}

fn full_tiling_cell(fill: [f32; 4], cell: f32) -> DisplayList {
    let extent = (cell * 1_000_000.0).round() as i64;
    DisplayList {
        ops: vec![DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(0, 0)),
                PathSegment::LineTo(Point::new(extent, 0)),
                PathSegment::LineTo(Point::new(extent, extent)),
                PathSegment::LineTo(Point::new(0, extent)),
                PathSegment::Close,
            ],
            bbox: Rect::new(0, 0, extent, extent),
            fill: Some(fill),
            stroke: None,
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: crate::BlendMode::Normal,
        }],
    }
}

#[test]
fn tiling_patterns_reuse_scratch_without_stale_pixels() {
    let pattern = |fill: [f32; 4], cell: u32| {
        let extent = cell as f32;
        crate::TilingPatternData {
            cell: Arc::new(full_tiling_cell(fill, extent)),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: [0.0, 0.0, extent, extent],
            x_step: extent,
            y_step: extent,
            colored: true,
        }
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 60.0,
        height: 60.0,
        scale: 1.0,
        rotate: 0,
    };
    let large = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(0, 0, 60_000_000, 60_000_000),
            pattern: Arc::new(pattern([1.0, 0.0, 0.0, 1.0], 10)),
            tint: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    render(&large, &viewport).expect("large tiling");
    let small = DisplayList {
        ops: vec![DrawOp::TilingPattern {
            bbox: Rect::new(20_000_000, 20_000_000, 40_000_000, 40_000_000),
            pattern: Arc::new(pattern([0.0, 0.0, 1.0, 1.0], 4)),
            tint: None,
            alpha: 1.0,
            blend: crate::BlendMode::Normal,
        }],
    };
    let first = render(&small, &viewport).expect("small tiling");
    let second = render(&small, &viewport).expect("reused small tiling");
    assert_eq!(first.data(), second.data());
    let pixel = |x: usize, y: usize| {
        let offset = (y * first.width() as usize + x) * 4;
        first.data()[offset..offset + 4].to_vec()
    };
    assert_eq!(pixel(5, 5), vec![255, 255, 255, 255]);
    assert_eq!(pixel(35, 35), vec![0, 0, 255, 255]);
}

#[cfg(feature = "freetype-text")]
#[test]
fn freetype_glyph_reuses_scratch_across_draws() {
    let font = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../torcular-content/data/fonts/LiberationSans-Regular.ttf"
    ))
    .expect("bundled Liberation Sans");
    let face = Arc::new(font);
    let gid = torcular_freetype::glyph_index(face.as_slice(), 0, 'A').expect("glyph index");
    let glyph = |fill: [f32; 4]| {
        let face = Arc::clone(&face);
        DrawOp::Glyph {
            face,
            face_index: 0,
            gid,
            hinted: true,
            mm_weight: 0,
            mm_width: 0.0,
            linear: [16.0, 0.0, 0.0, 16.0],
            origin: Point::new(10_000_000, 50_000_000),
            fill,
            bbox: Rect::new(10_000_000, 20_000_000, 40_000_000, 55_000_000),
            blend: crate::BlendMode::Normal,
        }
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 64.0,
        height: 64.0,
        scale: 1.0,
        rotate: 0,
    };
    let red = DisplayList {
        ops: vec![glyph([1.0, 0.0, 0.0, 1.0])],
    };
    let blue = DisplayList {
        ops: vec![glyph([0.0, 0.0, 1.0, 1.0])],
    };
    let red_first = render(&red, &viewport).expect("red glyph");
    let _blue = render(&blue, &viewport).expect("blue glyph");
    let red_second = render(&red, &viewport).expect("reused red glyph");
    assert_eq!(red_first.data(), red_second.data());
    assert!(red_first
        .data()
        .chunks_exact(4)
        .any(|pixel| pixel[0] > pixel[2]));
    assert!(_blue
        .data()
        .chunks_exact(4)
        .any(|pixel| pixel[2] > pixel[0]));
}

#[test]
fn large_layer_regions_crop_to_exact_device_bounds() {
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
        scale: 1.0,
        rotate: 0,
    };
    let transform = skia_transform(viewport.transform());
    let target = layer_test_rect(13.0, 13.0, 92.0, 92.0, [1.0, 0.5, 0.25, 0.9], true);
    let region = ops_device_region(std::slice::from_ref(&target), transform, 100, 100, None)
        .expect("known bbox");
    assert_eq!(region, (5, 0, 95, 95), "large bbox maps to a 90.25% region");
    assert_eq!(u64::from(region.2) * u64::from(region.3) * 10, 95 * 95 * 10);
    assert!(u64::from(region.2) * u64::from(region.3) * 10 >= 100 * 100 * 9);
    assert_ne!(region, (0, 0, 100, 100));
    assert_eq!(
        bounded_layer_region(region, 100, 100),
        region,
        "large regions keep their exact device bbox instead of going full-canvas"
    );
    let group = DrawOp::Group {
        alpha: 0.9,
        blend: crate::BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![target],
    };
    assert_eq!(
        group_device_bounds(&[group], transform, 100, 100, None),
        Some(region),
        "large groups also crop to their device bbox"
    );
}

#[test]
fn large_soft_mask_layers_match_full_canvas() {
    let mask = vec![
        layer_test_rect(14.0, 15.0, 90.0, 88.0, [0.75, 0.75, 0.75, 0.9], true),
        layer_test_rect(22.0, 24.0, 82.0, 80.0, [0.4, 0.4, 0.4, 0.7], true),
    ];
    let target = vec![
        layer_test_rect(13.0, 13.0, 92.0, 92.0, [0.9, 0.25, 0.2, 0.85], true),
        layer_test_rect(20.5, 24.25, 78.5, 82.0, [0.15, 0.65, 0.8, 0.75], true),
    ];
    let mut transfer = [0u8; 256];
    for (index, value) in transfer.iter_mut().enumerate() {
        *value = ((index as f32 * 0.7) + 30.0).round() as u8;
    }
    let ops = vec![
        layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.92, 0.88, 0.96, 1.0], false),
        soft_mask_test_op(
            mask.clone(),
            true,
            Some([0.35, 0.35, 0.35, 1.0]),
            Some(Arc::new(transfer)),
            target.clone(),
        ),
        soft_mask_test_op(mask, false, None, None, target),
    ];
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 96.0,
            height: 104.0,
            scale: 1.15,
            rotate: 90,
        },
    ];
    for viewport in &viewports {
        assert_layer_crop_matches_full(ops.clone(), viewport, "large soft mask");
    }
}

#[test]
fn large_clip_masks_match_full_canvas() {
    let large_diamond = vec![
        PathSegment::MoveTo(Point::new(50_000_000, 1_000_000)),
        PathSegment::LineTo(Point::new(99_000_000, 50_000_000)),
        PathSegment::LineTo(Point::new(50_000_000, 99_000_000)),
        PathSegment::LineTo(Point::new(1_000_000, 50_000_000)),
        PathSegment::Close,
    ];
    let nested_rect = DrawOp::Clip {
        bbox: Rect::new(20_000_000, 22_000_000, 82_000_000, 80_000_000),
        segments: Vec::new().into(),
        even_odd: false,
        stroke: None,
        ops: vec![layer_test_rect(
            21.5,
            23.5,
            80.5,
            78.5,
            [0.85, 0.35, 0.2, 0.8],
            true,
        )],
    };
    let general = DrawOp::Clip {
        bbox: Rect::new(1_000_000, 1_000_000, 99_000_000, 99_000_000),
        segments: large_diamond.into(),
        even_odd: false,
        stroke: None,
        ops: vec![
            layer_test_rect(2.0, 2.0, 98.0, 98.0, [0.1, 0.55, 0.9, 0.7], true),
            nested_rect,
        ],
    };
    let general_list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.9, 0.9, 0.85, 1.0], false),
            general,
        ],
    };
    let stroke_segments = vec![
        PathSegment::MoveTo(Point::new(9_500_000, 9_500_000)),
        PathSegment::LineTo(Point::new(90_300_000, 9_500_000)),
        PathSegment::LineTo(Point::new(90_300_000, 90_300_000)),
        PathSegment::LineTo(Point::new(9_500_000, 90_300_000)),
        PathSegment::Close,
    ];
    let stroke_list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.85, 0.9, 0.93, 1.0], false),
            DrawOp::Clip {
                bbox: Rect::new(9_300_000, 9_300_000, 90_500_000, 90_500_000),
                segments: stroke_segments.into(),
                even_odd: false,
                stroke: Some(Arc::new(crate::ClipStroke {
                    width: 0.1,
                    style: Some(Arc::new(crate::StrokeStyle {
                        miter_limit: 1.0,
                        ..Default::default()
                    })),
                })),
                ops: vec![
                    layer_test_rect(5.0, 5.0, 95.0, 95.0, [0.9, 0.4, 0.2, 0.75], true),
                    layer_test_rect(30.25, 35.5, 72.75, 70.25, [0.2, 0.7, 0.4, 0.65], true),
                ],
            },
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 92.0,
            height: 104.0,
            scale: 1.2,
            rotate: 270,
        },
    ];
    for viewport in &viewports {
        for (label, list) in [
            ("general clip", &general_list),
            ("stroke clip", &stroke_list),
        ] {
            let cropped = render(list, viewport).expect("cropped clip");
            let full = with_full_canvas_layers(|| render(list, viewport).expect("full clip"));
            assert_eq!(cropped.data(), full.data(), "{label}");
        }
    }
}

fn tinted_smask_test_image() -> Arc<ImageData> {
    let mut rgb = Vec::with_capacity(8 * 8 * 3);
    for y in 0..8u32 {
        for x in 0..8u32 {
            rgb.extend_from_slice(&[
                ((x * 31 + y * 17) % 256) as u8,
                ((x * 13 + y * 47) % 256) as u8,
                ((x * 53 + y * 29) % 256) as u8,
            ]);
        }
    }
    let smask_data: Vec<u8> = (0..64u32).map(|index| (index * 4 + 7) as u8).collect();
    let base = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
        data: Arc::new(rgb),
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
    let smask = ImageData {
        lab: false,
        width: 8,
        height: 8,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(smask_data),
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
    let mut image = base;
    image.smask = Some(Arc::new(smask));
    Arc::new(image)
}

#[test]
fn large_tinted_images_match_full_canvas() {
    let image = tinted_smask_test_image();
    let group = DrawOp::Group {
        alpha: 1.0,
        blend: crate::BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![
            DrawOp::Image {
                bbox: Rect::new(13_000_000, 13_000_000, 92_000_000, 92_000_000),
                image: Arc::clone(&image),
                matrix: [79.0, 0.0, 0.0, 79.0, 13.0, 13.0],
                tint: Some([0.2, 0.6, 0.9, 0.8]),
                ink: None,
                intent: 0,
                bpc: None,
                alpha: 0.9,
                blend: crate::BlendMode::Normal,
            },
            DrawOp::Image {
                bbox: Rect::new(20_000_000, 20_000_000, 70_000_000, 70_000_000),
                image,
                matrix: [28.0, 6.0, -5.0, 26.0, 22.0, 24.0],
                tint: Some([0.8, 0.2, 0.1, 0.7]),
                ink: None,
                intent: 0,
                bpc: None,
                alpha: 0.85,
                blend: crate::BlendMode::Multiply,
            },
        ],
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.9, 0.92, 0.95, 1.0], false),
            group,
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 80.0,
            scale: 1.1,
            rotate: 180,
        },
    ];
    for viewport in &viewports {
        let first = render(&list, viewport).expect("tinted first render");
        let second = render(&list, viewport).expect("tinted repeated render");
        assert_eq!(first.data(), second.data(), "reused tinted buffers");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full tinted"));
        assert_eq!(first.data(), full.data(), "large tinted A/B");
    }
}

#[test]
fn large_nested_groups_match_full_canvas() {
    let inner = DrawOp::Group {
        alpha: 0.9,
        blend: crate::BlendMode::Screen,
        isolated: true,
        knockout: false,
        gray: true,
        ops: vec![
            layer_test_rect(13.0, 13.0, 92.0, 50.0, [0.85, 0.2, 0.15, 0.8], true),
            layer_test_rect(13.0, 50.0, 92.0, 92.0, [0.2, 0.55, 0.9, 0.75], true),
        ],
    };
    let outer = DrawOp::Group {
        alpha: 0.88,
        blend: crate::BlendMode::Multiply,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![
            layer_test_rect(14.0, 15.0, 90.0, 88.0, [0.9, 0.8, 0.25, 0.7], true),
            inner,
        ],
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.95, 0.9, 0.85, 1.0], false),
            outer,
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 90.0,
            height: 110.0,
            scale: 1.25,
            rotate: 90,
        },
    ];
    for viewport in &viewports {
        assert_layer_crop_matches_full(list.ops.clone(), viewport, "nested large groups");
    }
}

#[test]
fn large_knockout_groups_match_full_canvas() {
    let knockout = DrawOp::Group {
        alpha: 0.85,
        blend: crate::BlendMode::Multiply,
        isolated: false,
        knockout: true,
        gray: false,
        ops: vec![
            layer_test_rect(13.0, 13.0, 92.0, 50.0, [1.0, 0.9, 0.1, 0.7], true),
            layer_test_rect(13.0, 50.0, 92.0, 92.0, [0.1, 0.4, 0.95, 0.7], true),
        ],
    };
    let list = DisplayList {
        ops: vec![
            layer_test_rect(0.0, 0.0, 100.0, 100.0, [0.85, 0.9, 0.95, 1.0], false),
            knockout,
        ],
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 75.0,
            scale: 1.2,
            rotate: 180,
        },
    ];
    for viewport in &viewports {
        let first = render(&list, viewport).expect("knockout first render");
        let second = render(&list, viewport).expect("knockout repeated render");
        assert_eq!(first.data(), second.data(), "reused knockout buffers");
        let full = with_full_canvas_layers(|| render(&list, viewport).expect("full knockout"));
        assert_eq!(first.data(), full.data(), "large knockout A/B");
    }
}

#[test]
fn raw_rgb_lut_image_uses_cached_colour_conversions() {
    let lut = crate::cmyk_icc::RgbLutTransform::parse(&rgb_lut_profile()).expect("parse rgb lut");
    let colours = [
        [255u8, 0, 0],
        [128, 0, 0],
        [255, 0, 0],
        [64, 128, 192],
        [128, 0, 0],
        [255, 255, 255],
        [0, 0, 0],
        [64, 128, 192],
    ];
    let mut data = Vec::new();
    for colour in colours {
        data.extend_from_slice(&colour);
    }
    let image = ImageData {
        lab: false,
        width: colours.len() as u32,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Rgb,
        filter: ImageFilter::Raw,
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
        icc: Some(Arc::new(crate::IccProfile::Rgb(crate::RgbProfile::Lut(
            lut.clone(),
        )))),
        interpolate: false,
    };
    let (width, height, rgba) = decode_image_rgba(&image, 1, OFF).expect("decode rgb lut image");
    assert_eq!((width, height), (colours.len() as u32, 1));
    for (index, colour) in colours.iter().enumerate() {
        let want = lut.apply_with_policy(*colour, 1, OFF);
        assert_eq!(&rgba[index * 4..index * 4 + 3], &want, "pixel {index}");
        assert_eq!(rgba[index * 4 + 3], 255);
    }
    let (_, _, again) = decode_image_rgba(&image, 1, OFF).expect("repeat cached decode");
    assert_eq!(rgba, again);
    assert_eq!(lut.apply([128, 0, 0]), [119, 119, 119]);
}

#[test]
fn raw_cmyk_icc_image_uses_cached_colour_conversions() {
    let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
    else {
        return;
    };
    let profile = crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse default_cmyk");
    let fresh = crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse fresh profile");
    let colours = [
        [0u8, 0, 0, 0],
        [0, 255, 0, 0],
        [128, 64, 32, 16],
        [0, 255, 0, 0],
        [0, 0, 0, 255],
        [128, 64, 32, 16],
        [255, 0, 0, 0],
        [0, 0, 255, 0],
    ];
    let mut samples = Vec::new();
    for colour in colours {
        samples.extend_from_slice(&colour);
    }
    let image = ImageData {
        lab: false,
        width: colours.len() as u32,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Cmyk,
        filter: ImageFilter::Raw,
        data: Arc::new(samples),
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
        icc: Some(Arc::new(crate::IccProfile::Cmyk(profile.clone()))),
        interpolate: false,
    };
    let (_, _, rgba) = decode_image_rgba(&image, 1, OFF).expect("decode cmyk icc image");
    for (index, colour) in colours.iter().enumerate() {
        let want = profile.apply_with_policy(*colour, 1, OFF);
        assert_eq!(&rgba[index * 4..index * 4 + 3], &want, "pixel {index}");
        assert_eq!(
            want,
            fresh.apply_with_policy(*colour, 1, OFF),
            "fresh profile parity {index}"
        );
        assert_eq!(rgba[index * 4 + 3], 255);
    }
    let (_, _, again) = decode_image_rgba(&image, 1, OFF).expect("repeat cached decode");
    assert_eq!(rgba, again);
}

#[test]
fn raw_gray_icc_image_uses_cached_table_for_all_byte_values() {
    let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_gray.icc")
    else {
        return;
    };
    let profile = crate::icc::GrayTransform::parse(&data).expect("parse default_gray");
    let samples: Vec<u8> = (0..=255).map(|value| value as u8).collect();
    let image = ImageData {
        lab: false,
        width: 256,
        height: 1,
        bits_per_component: 8,
        color_space: ImageColorSpace::Gray,
        filter: ImageFilter::Raw,
        data: Arc::new(samples),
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
        icc: Some(Arc::new(crate::IccProfile::Gray(profile.clone()))),
        interpolate: false,
    };
    let (_, _, rgba) = decode_image_rgba(&image, 0, OFF).expect("decode gray icc image");
    for value in 0..=255u8 {
        let want = profile.apply_with_policy(value, 0, OFF);
        let pixel = &rgba[usize::from(value) * 4..usize::from(value) * 4 + 3];
        assert_eq!(pixel, &want, "gray {value}");
        assert_eq!(want, profile.apply(value), "apply parity {value}");
    }
}
