//! Image decoding, stretch resampling, image cache and ink colour paths.

use super::*;

/// The tiny-skia stroke parameters for a PDF stroke width and style.
/// The stroke outline of `path` drawn in the isotropic space and put back
/// through the residual shape matrix, so a non-uniform CTM gets the elliptical
/// pen PDF asks for (`cfx_agg_devicedriver.cpp:1656-1676`).
pub(crate) fn anisotropic_outline(
    path: &tiny_skia::Path,
    residual: [f32; 6],
    spec: &Stroke,
) -> Option<tiny_skia::Path> {
    let [a, b, c, d, e, f] = residual;
    let determinant = a * d - b * c;
    if determinant.abs() < 1e-6 {
        return None;
    }
    let inverse = Transform::from_row(
        d / determinant,
        -b / determinant,
        -c / determinant,
        a / determinant,
        (c * f - d * e) / determinant,
        (b * e - a * f) / determinant,
    );
    let forward = Transform::from_row(a, b, c, d, e, f);
    let local = path.clone().transform(inverse)?;
    let outline = PathStroker::new().stroke(&local, spec, 1.0)?;
    outline.transform(forward)
}

pub(crate) fn stroke_spec(
    width: f32,
    style: Option<&crate::StrokeStyle>,
    viewport: &Viewport,
) -> Stroke {
    let mut spec = Stroke {
        // pdfium floors the effective width at one device pixel; a zero PDF
        // width is a hairline, not an invisible line.
        width: width.max(1.0 / viewport.scale),
        ..Stroke::default()
    };
    if let Some(style) = style {
        spec.miter_limit = style.miter_limit.max(1.0);
        spec.line_cap = match style.cap {
            crate::StrokeCap::Butt => LineCap::Butt,
            crate::StrokeCap::Round => LineCap::Round,
            crate::StrokeCap::Square => LineCap::Square,
        };
        spec.line_join = match style.join {
            crate::StrokeJoin::Miter => LineJoin::Miter,
            crate::StrokeJoin::Round => LineJoin::Round,
            crate::StrokeJoin::Bevel => LineJoin::Bevel,
        };
        if !style.dash.is_empty() {
            // A dash cycle below 0.1 device pixels is solid in practice;
            // pdfium falls back to a solid line.
            let cycle: f32 = style.dash.iter().sum();
            if cycle * viewport.scale >= 0.1 {
                spec.dash = StrokeDash::new(style.dash.clone(), style.dash_offset);
            }
        }
    }
    spec
}

/// Largest intermediate image we pre-scale in memory.  Beyond this the
/// canvas would only hold a fraction of the result, so keep drawing scaled.
pub(crate) const PDFIUM_STRETCH_MAX_PIXELS: u64 = 16 << 20;

/// pdfium forces bilinear sampling for images whose decoded bitmap exceeds
/// `kHugeImageSize` (60,000,000 bytes; cpdf_dib.h:39,
/// cpdf_imagerenderer.cpp:438-446) unless halftoning is requested.
/// pdfium's geometric force-bilinear rule (CStretchEngine::
/// UseInterpolateBilinear, cstretchengine.cpp:127-134): bilinear unless
/// /Interpolate already set it, evaluated per stretch with the DEST rect
/// dimensions 鈥?`dest_height / 8 < src_width * src_height / dest_width`,
/// both integer divisions.
pub(crate) fn pdfium_forces_bilinear(dest_w: u32, dest_h: u32, src_w: u32, src_h: u32) -> bool {
    dest_w != 0 && (dest_h as u64) / 8 < u64::from(src_w) * u64::from(src_h) / u64::from(dest_w)
}

/// One 16.16 fixed-point source weight: `(source index, weight)`.
pub(crate) type StretchWeight = (usize, u32);

const CANCEL_PIXELS_PER_CHECK: usize = 4096;

/// Visits RGBA pixels in chunks, checking cancellation between chunks.  Tiny
/// buffers make one iteration and skip the check entirely; the caller's
/// outer loop already checked before entering the decoder.
fn each_rgba_cancellable(rgba: &mut [u8], mut visit: impl FnMut(&mut [u8; 4])) -> bool {
    for (chunk_index, chunk) in rgba
        .as_chunks_mut::<4>()
        .0
        .chunks_mut(CANCEL_PIXELS_PER_CHECK)
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return false;
        }
        for pixel in chunk {
            visit(pixel);
        }
    }
    true
}

/// pdfium's `CStretchEngine::WeightTable` weights for one axis: an
/// area-average (box) filter over the destination pixel's source footprint
/// when minifying, nearest sampling at the destination pixel centre when
/// magnifying, or a two-tap bilinear sample at the interpolation point when
/// `/Interpolate` is set.  Weights use 16.16 fixed point with pdfium's
/// rounding-error redistribution so each row sums to exactly `1 << 16`.
#[cfg(test)]
pub(crate) fn stretch_weights(dest_len: usize, src_len: usize) -> Vec<Vec<StretchWeight>> {
    stretch_weights_with(dest_len, src_len, false)
}

pub(crate) fn stretch_weights_with(
    dest_len: usize,
    src_len: usize,
    interpolate: bool,
) -> Vec<Vec<StretchWeight>> {
    const ONE: i64 = 1 << 16;
    let scale = src_len as f64 / dest_len as f64;
    let mut table = Vec::with_capacity(dest_len);
    for dp in 0..dest_len {
        if dp & 1023 == 0 && render_cancelled() {
            return table;
        }
        if scale < 1.0 {
            let pos = dp as f64 * scale + scale / 2.0;
            if interpolate {
                // Bilinear: the two source samples around the mapped point
                // with their 16.16 fractional weights (pdfium
                // cstretchengine.cpp:170-193).
                let src_start = ((pos - 0.5).floor().max(0.0) as usize).min(src_len - 1);
                let src_end = ((pos + 0.5).floor() as i64).clamp(0, src_len as i64 - 1) as usize;
                if src_start >= src_end {
                    table.push(vec![(src_start, ONE as u32)]);
                } else {
                    let second = ((pos - src_start as f64 - 0.5) * ONE as f64)
                        .round()
                        .clamp(0.0, ONE as f64) as u32;
                    table.push(vec![
                        (src_start, ONE as u32 - second),
                        (src_start + 1, second),
                    ]);
                }
                continue;
            }
            // Magnification: sample at the destination pixel centre.
            let pos = pos.floor();
            let pos = (pos.max(0.0) as usize).min(src_len - 1);
            table.push(vec![(pos, ONE as u32)]);
            continue;
        }
        let src_start = dp as f64 * scale;
        let start_i = (src_start.floor().max(0.0) as usize).min(src_len - 1);
        let end_i = (((src_start + scale).floor() as i64).clamp(0, src_len as i64 - 1)) as usize;
        let mut weights: Vec<StretchWeight> = Vec::new();
        if start_i > end_i {
            weights.push((start_i, ONE as u32));
            table.push(weights);
            continue;
        }
        let mut remaining = ONE;
        let mut rounding_error = 0.0f64;
        for j in start_i..end_i {
            let (dest_start, dest_end) = (j as f64 / scale, (j + 1) as f64 / scale);
            let (dest_start, dest_end) = (dest_start.min(dest_end), dest_start.max(dest_end));
            let area_start = dest_start.max(dp as f64);
            let area_end = dest_end.min((dp + 1) as f64);
            let weight = (area_end - area_start).max(0.0) + rounding_error;
            let fixed = (weight * ONE as f64).round() as i64;
            if fixed != 0 {
                weights.push((j, fixed as u32));
            }
            remaining -= fixed;
            rounding_error = weight - fixed as f64 / ONE as f64;
        }
        if remaining > 0 && remaining <= ONE {
            weights.push((end_i, remaining as u32));
        } else if let Some(last) = weights.last_mut() {
            // pdfium drops the tail position and folds the remainder into
            // the previous weight; folding keeps the row at exactly 1.0.
            last.1 = (last.1 as i64 + remaining).clamp(0, ONE) as u32;
        }
        table.push(weights);
    }
    table
}

/// Resample a premultiplied RGBA pixmap to `dest_w` x `dest_h` the way
/// pdfium does (rows first, then columns).  Returns `None` when no
/// resampling is needed or the destination is too large to buffer.

struct StretchTable {
    taps: Vec<Vec<StretchWeight>>,
    nearest: bool,
    /// For a nearest table, the source index of every destination position as
    /// a flat array so the magnify hot loop avoids nested `Vec` lookups.
    indices: Vec<u32>,
}

fn stretch_weights_cached(
    dest_len: usize,
    src_len: usize,
    interpolate: bool,
) -> Option<Arc<StretchTable>> {
    let key = (dest_len, src_len, interpolate);
    STRETCH_WEIGHTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(weights) = cache.get(&key) {
            return Some(Arc::clone(weights));
        }
        if cache.len() >= STRETCH_WEIGHT_CACHE {
            cache.clear();
        }
        let taps = stretch_weights_with(dest_len, src_len, interpolate);
        if render_cancelled() {
            return None;
        }
        let nearest = taps
            .iter()
            .all(|weights| weights.len() == 1 && weights[0].1 == 1 << 16);
        let indices = if nearest {
            taps.iter().map(|weights| weights[0].0 as u32).collect()
        } else {
            Vec::new()
        };
        let weights = Arc::new(StretchTable {
            taps,
            nearest,
            indices,
        });
        cache.insert(key, Arc::clone(&weights));
        Some(weights)
    })
}

thread_local! {
    static STRETCH_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

const STRETCH_SCRATCH_RETAIN: usize = 256 * 1024;

fn take_stretch_scratch(len: usize) -> Vec<u8> {
    let mut scratch = STRETCH_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if scratch.len() < len {
        scratch.resize(len, 0);
    } else {
        scratch.truncate(len);
    }
    scratch
}

fn release_stretch_scratch(scratch: Vec<u8>) {
    if scratch.capacity() <= STRETCH_SCRATCH_RETAIN {
        STRETCH_SCRATCH.with(|cell| *cell.borrow_mut() = scratch);
    }
}

#[cfg(test)]
pub(crate) fn pdfium_stretch(
    pixmap: PixmapRef,
    dest_w: u32,
    dest_h: u32,
    interpolate: bool,
) -> Option<Pixmap> {
    pdfium_stretch_scratch(pixmap, dest_w, dest_h, interpolate).map(ScratchPixmap::into_pixmap)
}

pub(crate) fn pdfium_stretch_scratch(
    pixmap: PixmapRef,
    dest_w: u32,
    dest_h: u32,
    interpolate: bool,
) -> Option<ScratchPixmap> {
    let src_w = pixmap.width() as usize;
    let src_h = pixmap.height() as usize;
    if dest_w == 0 || dest_h == 0 || src_w == 0 || src_h == 0 {
        return None;
    }
    if dest_w as usize == src_w && dest_h as usize == src_h {
        return None;
    }
    if u64::from(dest_w) * u64::from(dest_h) > PDFIUM_STRETCH_MAX_PIXELS {
        return None;
    }
    if render_cancelled() {
        return None;
    }
    let src = pixmap.data();
    let src_stride = pixmap.width() as usize * 4;
    let weights_y = stretch_weights_cached(dest_h as usize, src_h, interpolate)?;
    let weights_x = stretch_weights_cached(dest_w as usize, src_w, interpolate)?;
    // Nearest-neighbour magnification has one exact tap per axis; copy the
    // source pixels directly instead of running two weighted passes.
    if weights_y.nearest && weights_x.nearest {
        let mut out = ScratchPixmap::take_uncleared(dest_w, dest_h)?;
        let out_data = out.data_mut();
        let out_stride = dest_w as usize * 4;
        let x_indices = &weights_x.indices;
        for (dy, &sy) in weights_y.indices.iter().enumerate() {
            if dy & 15 == 0 && render_cancelled() {
                return None;
            }
            let source_row = sy as usize * src_stride;
            let out_row = dy * out_stride;
            let out_row = &mut out_data[out_row..out_row + out_stride];
            for (block_index, block) in x_indices.chunks(CANCEL_PIXELS_PER_CHECK).enumerate() {
                if block_index != 0 && render_cancelled() {
                    return None;
                }
                let dst_start = block_index * CANCEL_PIXELS_PER_CHECK * 4;
                let out_block = &mut out_row[dst_start..dst_start + block.len() * 4];
                for (dst, &sx) in out_block.chunks_exact_mut(4).zip(block.iter()) {
                    let source = source_row + sx as usize * 4;
                    dst.copy_from_slice(&src[source..source + 4]);
                }
            }
        }
        return Some(out);
    }
    // Vertical pass into an intermediate buffer at source width.  The common
    // area-average filters are 1-4 taps; keeping them in registers avoids a
    // read/write of the u32 accumulator row for every destination row and
    // lets the simple tap loops vectorise.
    const CHUNK_BYTES: usize = CANCEL_PIXELS_PER_CHECK * 4;
    let row_bytes = src_w * 4;
    let mut intermediate = take_stretch_scratch(dest_h as usize * row_bytes);
    let mut acc: Vec<u32> = Vec::new();
    let mut cancelled = false;
    'vertical: for (dy, weights) in weights_y.taps.iter().enumerate() {
        if dy & 15 == 0 && render_cancelled() {
            cancelled = true;
            break;
        }
        let out = &mut intermediate[dy * row_bytes..(dy + 1) * row_bytes];
        let row = |sy: usize| &src[sy * src_stride..(sy + 1) * src_stride];
        match weights.as_slice() {
            [(sy0, w0)] => {
                let row0 = row(*sy0);
                let mut offset = 0usize;
                while offset < row_bytes {
                    if offset != 0 && render_cancelled() {
                        cancelled = true;
                        break 'vertical;
                    }
                    let end = (offset + CHUNK_BYTES).min(row_bytes);
                    let out_chunk = &mut out[offset..end];
                    let r0 = &row0[offset..end];
                    for (dst, &byte) in out_chunk.iter_mut().zip(r0.iter()) {
                        *dst = ((*w0 * u32::from(byte)) >> 16) as u8;
                    }
                    offset = end;
                }
            }
            [(sy0, w0), (sy1, w1)] => {
                let row0 = row(*sy0);
                let row1 = row(*sy1);
                let mut offset = 0usize;
                while offset < row_bytes {
                    if offset != 0 && render_cancelled() {
                        cancelled = true;
                        break 'vertical;
                    }
                    let end = (offset + CHUNK_BYTES).min(row_bytes);
                    let out_chunk = &mut out[offset..end];
                    let r0 = &row0[offset..end];
                    let r1 = &row1[offset..end];
                    for ((dst, &b0), &b1) in out_chunk.iter_mut().zip(r0.iter()).zip(r1.iter()) {
                        let cell = *w0 * u32::from(b0) + *w1 * u32::from(b1);
                        *dst = (cell >> 16) as u8;
                    }
                    offset = end;
                }
            }
            [(sy0, w0), (sy1, w1), (sy2, w2)] => {
                let row0 = row(*sy0);
                let row1 = row(*sy1);
                let row2 = row(*sy2);
                let mut offset = 0usize;
                while offset < row_bytes {
                    if offset != 0 && render_cancelled() {
                        cancelled = true;
                        break 'vertical;
                    }
                    let end = (offset + CHUNK_BYTES).min(row_bytes);
                    let out_chunk = &mut out[offset..end];
                    let r0 = &row0[offset..end];
                    let r1 = &row1[offset..end];
                    let r2 = &row2[offset..end];
                    for (((dst, &b0), &b1), &b2) in out_chunk
                        .iter_mut()
                        .zip(r0.iter())
                        .zip(r1.iter())
                        .zip(r2.iter())
                    {
                        let cell = *w0 * u32::from(b0) + *w1 * u32::from(b1) + *w2 * u32::from(b2);
                        *dst = (cell >> 16) as u8;
                    }
                    offset = end;
                }
            }
            [(sy0, w0), (sy1, w1), (sy2, w2), (sy3, w3)] => {
                let row0 = row(*sy0);
                let row1 = row(*sy1);
                let row2 = row(*sy2);
                let row3 = row(*sy3);
                let mut offset = 0usize;
                while offset < row_bytes {
                    if offset != 0 && render_cancelled() {
                        cancelled = true;
                        break 'vertical;
                    }
                    let end = (offset + CHUNK_BYTES).min(row_bytes);
                    let out_chunk = &mut out[offset..end];
                    let r0 = &row0[offset..end];
                    let r1 = &row1[offset..end];
                    let r2 = &row2[offset..end];
                    let r3 = &row3[offset..end];
                    for ((((dst, &b0), &b1), &b2), &b3) in out_chunk
                        .iter_mut()
                        .zip(r0.iter())
                        .zip(r1.iter())
                        .zip(r2.iter())
                        .zip(r3.iter())
                    {
                        let cell = *w0 * u32::from(b0)
                            + *w1 * u32::from(b1)
                            + *w2 * u32::from(b2)
                            + *w3 * u32::from(b3);
                        *dst = (cell >> 16) as u8;
                    }
                    offset = end;
                }
            }
            _ => {
                if acc.len() != row_bytes {
                    acc.resize(row_bytes, 0);
                }
                acc.fill(0);
                for &(sy, weight) in weights {
                    if render_cancelled() {
                        cancelled = true;
                        break 'vertical;
                    }
                    let row = row(sy);
                    for (cell, &byte) in acc.iter_mut().zip(row.iter()) {
                        *cell += weight * u32::from(byte);
                    }
                }
                for (dst, &cell) in out.iter_mut().zip(acc.iter()) {
                    *dst = (cell >> 16) as u8;
                }
            }
        }
    }
    if cancelled {
        release_stretch_scratch(intermediate);
        return None;
    }
    // Horizontal pass into the destination pixmap.
    let mut out = match ScratchPixmap::take_uncleared(dest_w, dest_h) {
        Some(out) => out,
        None => {
            release_stretch_scratch(intermediate);
            return None;
        }
    };
    let out_data = out.data_mut();
    let out_stride = dest_w as usize * 4;
    'horizontal: for dy in 0..dest_h as usize {
        if dy & 15 == 0 && render_cancelled() {
            cancelled = true;
            break;
        }
        let row = &intermediate[dy * row_bytes..(dy + 1) * row_bytes];
        let out_row = &mut out_data[dy * out_stride..(dy + 1) * out_stride];
        for (block_index, weights_block) in
            weights_x.taps.chunks(CANCEL_PIXELS_PER_CHECK).enumerate()
        {
            if block_index != 0 && render_cancelled() {
                cancelled = true;
                break 'horizontal;
            }
            let dx_base = block_index * CANCEL_PIXELS_PER_CHECK;
            for (offset, weights) in weights_block.iter().enumerate() {
                let dx = dx_base + offset;
                let dst = &mut out_row[dx * 4..dx * 4 + 4];
                match weights.as_slice() {
                    [(sx0, w0)] => {
                        let source = &row[sx0 * 4..sx0 * 4 + 4];
                        for c in 0..4 {
                            dst[c] = ((*w0 * u32::from(source[c])) >> 16) as u8;
                        }
                    }
                    [(sx0, w0), (sx1, w1)] => {
                        let source0 = &row[sx0 * 4..sx0 * 4 + 4];
                        let source1 = &row[sx1 * 4..sx1 * 4 + 4];
                        for c in 0..4 {
                            let cell = *w0 * u32::from(source0[c]) + *w1 * u32::from(source1[c]);
                            dst[c] = (cell >> 16) as u8;
                        }
                    }
                    [(sx0, w0), (sx1, w1), (sx2, w2)] => {
                        let source0 = &row[sx0 * 4..sx0 * 4 + 4];
                        let source1 = &row[sx1 * 4..sx1 * 4 + 4];
                        let source2 = &row[sx2 * 4..sx2 * 4 + 4];
                        for c in 0..4 {
                            let cell = *w0 * u32::from(source0[c])
                                + *w1 * u32::from(source1[c])
                                + *w2 * u32::from(source2[c]);
                            dst[c] = (cell >> 16) as u8;
                        }
                    }
                    _ => {
                        let mut acc = [0u32; 4];
                        for &(sx, weight) in weights {
                            let source = &row[sx * 4..sx * 4 + 4];
                            for (c, cell) in acc.iter_mut().enumerate() {
                                *cell += weight * u32::from(source[c]);
                            }
                        }
                        for (c, cell) in acc.iter().enumerate() {
                            dst[c] = (cell >> 16) as u8;
                        }
                    }
                }
            }
        }
    }
    release_stretch_scratch(intermediate);
    if cancelled {
        return None;
    }
    Some(out)
}

/// Convert a rendered luminosity soft-mask group to an 8-bpp mask with
/// pdfium's Rec.601 byte weights, `(30R + 59G + 11B) / 100`
/// (`FXRGB2GRAY`, core/fxge/dib/fx_dib.h:210).  The mask buffer starts as an
/// opaque /BC backdrop (default black), so the channels are already the
/// composited colour and no unpremultiply is needed.
pub(crate) fn luminance_mask(pixmap: PixmapRef) -> Option<ScratchMask> {
    let mut mask = ScratchMask::take_uncleared(pixmap.width(), pixmap.height())?;
    let (pixels, _) = pixmap.data().as_chunks::<4>();
    for (chunk_index, (values, pixel_chunk)) in mask
        .data_mut()
        .chunks_mut(CANCEL_PIXELS_PER_CHECK)
        .zip(pixels.chunks(CANCEL_PIXELS_PER_CHECK))
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return None;
        }
        for (value, pixel) in values.iter_mut().zip(pixel_chunk) {
            let weighted =
                30 * u32::from(pixel[0]) + 59 * u32::from(pixel[1]) + 11 * u32::from(pixel[2]);
            *value = (weighted / 100) as u8;
        }
    }
    Some(mask)
}

pub(crate) fn blend_mode(mode: crate::BlendMode) -> tiny_skia::BlendMode {
    use crate::BlendMode as B;
    use tiny_skia::BlendMode as T;
    match mode {
        B::Normal => T::SourceOver,
        B::Multiply => T::Multiply,
        B::Screen => T::Screen,
        B::Overlay => T::Overlay,
        B::Darken => T::Darken,
        B::Lighten => T::Lighten,
        B::ColorDodge => T::ColorDodge,
        B::ColorBurn => T::ColorBurn,
        B::HardLight => T::HardLight,
        B::SoftLight => T::SoftLight,
        B::Difference => T::Difference,
        B::Exclusion => T::Exclusion,
        B::Hue => T::Hue,
        B::Saturation => T::Saturation,
        B::Color => T::Color,
        B::Luminosity => T::Luminosity,
    }
}

/// Identity of one decoded image.  The pointers are stable while the
/// display list (and therefore the `ImageData` Arcs) is alive; a cached
/// page reuses the same Arcs across every tile render.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ImageCacheKey {
    data: usize,
    data_len: usize,
    width: u32,
    height: u32,
    filter: u8,
    globals: usize,
    /// CCITT `/K`, `/Columns` and `/BlackIs1`, packed; zero for every other
    /// filter, so the existing keys keep their meaning.
    ccitt: u32,
    bits: u8,
    color_space: u8,
    palette: usize,
    cmyk_palette: usize,
    /// The profile behind an Indexed image's CMYK base: two images with the
    /// same palette tints but different profiles decode differently.
    cmyk_palette_icc: usize,
    /// The profile and source components behind an Indexed image's RGB base:
    /// the palette is re-converted per intent/BPC.
    palette_icc: usize,
    palette_src: usize,
    masks: usize,
    decode: usize,
    smask: usize,
    mask_image: usize,
    matte: usize,
    icc: usize,
    /// Address of the ink group's profile; an image inside one group decodes
    /// differently from the same image inside another.
    ink_dest: usize,
    /// 0 for the normal RGB conversion, 1/2 for an isolated CMYK group's ink
    /// passes; the same image decodes to different pixels per pass.
    ink: u8,
    /// The rendering intent; selects a different ICC LUT for a CMYK image.
    intent: u8,
    /// Black point compensation for the same profile conversion: 0 off,
    /// 1 on, 2 default; the three policies decode differently for a v4
    /// profile, so they must not share a cache entry.
    bpc: u8,
}

pub(crate) struct ImageCacheEntry {
    pixmap: Arc<Pixmap>,
    /// The source buffer the key's pointer refers to.  Addresses are reused
    /// after a document is dropped, so a hit is only valid while this weak
    /// reference still upgrades; otherwise a new image at the same address
    /// would receive the old pixels.
    data: std::sync::Weak<Vec<u8>>,
}

#[derive(Default)]
pub(crate) struct ImageCache {
    entries: HashMap<ImageCacheKey, ImageCacheEntry, FastBuildHasher>,
    order: VecDeque<ImageCacheKey>,
    bytes: usize,
}

/// Bounded decoded-image cache.  Tiling re-walks the display list once per
/// tile, so without this a full-page photo would be decoded for every tile.
/// Default decoded-image budget; JS can change it via
/// `TorcularDocument.setCacheLimits({imageBytes})`.
pub(crate) const IMAGE_CACHE_BUDGET_DEFAULT: usize = 64 * 1024 * 1024;

thread_local! {
    static IMAGE_CACHE_BUDGET_CELL: Cell<usize> = const { Cell::new(IMAGE_CACHE_BUDGET_DEFAULT) };
}

pub fn image_cache_budget() -> usize {
    IMAGE_CACHE_BUDGET_CELL.with(Cell::get)
}

pub fn set_image_cache_budget(bytes: usize) {
    IMAGE_CACHE_BUDGET_CELL.with(|cell| cell.set(bytes));
}

thread_local! {
    static IMAGE_CACHE: RefCell<ImageCache> = RefCell::new(ImageCache::default());
    /// When set, decoded images are used but not stored in the cache.
    /// Thumbnail rendering sets this so a sidebar sweep does not evict the
    /// page-render working set with full-resolution pixmaps nobody needs.
    static IMAGE_CACHE_SKIP: Cell<bool> = const { Cell::new(false) };
    /// When set, decoded images whose largest dimension exceeds the cap are
    /// reduced to it while decoding (DCT uses `jpeg-decoder`'s bounded scaled
    /// IDCT) and any remainder is box-downsampled to the cap.  Thumbnail
    /// rendering sets this: a 4000x3000 photograph decodes to 48 MB only to be
    /// drawn into a 100-pixel sidebar tile otherwise.
    static IMAGE_DECODE_CAP: Cell<Option<u32>> = const { Cell::new(None) };
}

thread_local! {
    /// Stretch weight tables keyed by (destination length, source length,
    /// interpolate).  A page can place thousands of images that share a
    /// handful of source sizes, so rebuilding the same table per placement
    /// (f64 area/weight math) is pure work.  Bounded and cleared as a whole.
    static STRETCH_WEIGHTS: RefCell<
        HashMap<(usize, usize, bool), Arc<StretchTable>, FastBuildHasher>,
    > = RefCell::new(HashMap::default());
}

const STRETCH_WEIGHT_CACHE: usize = 512;

/// Runs `f` with a decoded-image dimension cap (largest dimension, in
/// pixels).  Applies only to decodes inside `f`; the page-render paths
/// never set it, so their pixels are unchanged.
///
/// DCT images request the finest scaled IDCT whose output axes are both no
/// larger than the cap (`jpeg-decoder`'s `scale_to_fit`), so the codec
/// output buffer and conversion transient stay bounded by the cap.  When
/// even the 1/8 scale exceeds the cap, that small result is box-downsampled
/// to the cap by [`downsample_pixmap`].  Capped pixels therefore use scaled
/// IDCT rather than a box filter of the full image: smooth content stays
/// within a couple of levels of the uncapped render, and hard edges can
/// differ by scaled-IDCT anti-aliasing steps.  Uncapped and full-resolution
/// rendering never enters this path and remains byte-identical.
pub fn with_image_decode_cap<T>(max_dimension: Option<u32>, f: impl FnOnce() -> T) -> T {
    IMAGE_DECODE_CAP.with(|slot| {
        let previous = slot.replace(max_dimension);
        let result = f();
        slot.set(previous);
        result
    })
}

pub(crate) fn image_decode_cap() -> Option<u32> {
    IMAGE_DECODE_CAP.with(Cell::get)
}

/// Box-downsamples `pixmap` so its largest dimension is `cap`, preserving
/// the aspect ratio.  The data is premultiplied, so averaging the channels
/// linearly is the correct blend.
pub(crate) fn downsample_pixmap(pixmap: &Pixmap, cap: u32) -> Option<Pixmap> {
    if render_cancelled() {
        return None;
    }
    let (width, height) = (pixmap.width(), pixmap.height());
    let scale = width.max(height) as f64 / f64::from(cap);
    let target_w = ((f64::from(width) / scale).round() as u32).clamp(1, width);
    let target_h = ((f64::from(height) / scale).round() as u32).clamp(1, height);
    let source = pixmap.data();
    let source_w = width as usize;
    let mut out = Vec::with_capacity(target_w as usize * target_h as usize * 4);
    const TX_CHUNK: usize = 256;
    for ty in 0..target_h as usize {
        if ty & 15 == 0 && render_cancelled() {
            return None;
        }
        let y0 = ty as u64 * height as u64 / target_h as u64;
        let y1 = ((ty as u64 + 1) * height as u64 / target_h as u64).max(y0 + 1);
        let tall = y1 - y0 > 64;
        for tx_start in (0..target_w as usize).step_by(TX_CHUNK) {
            if tx_start != 0 && render_cancelled() {
                return None;
            }
            let tx_end = (tx_start + TX_CHUNK).min(target_w as usize);
            for tx in tx_start..tx_end {
                let x0 = tx as u64 * width as u64 / target_w as u64;
                let x1 = ((tx as u64 + 1) * width as u64 / target_w as u64).max(x0 + 1);
                let wide = x1 - x0 > 64;
                let mut sums = [0u64; 4];
                for y in y0..y1 {
                    if tall && (y - y0) & 31 == 0 && render_cancelled() {
                        return None;
                    }
                    let row = y as usize * source_w * 4;
                    for x in x0..x1 {
                        if wide && (x - x0) & 4095 == 0 && render_cancelled() {
                            return None;
                        }
                        let base = row + x as usize * 4;
                        sums[0] += u64::from(source[base]);
                        sums[1] += u64::from(source[base + 1]);
                        sums[2] += u64::from(source[base + 2]);
                        sums[3] += u64::from(source[base + 3]);
                    }
                }
                let count = ((y1 - y0) * (x1 - x0)) as u64;
                out.push((sums[0] / count) as u8);
                out.push((sums[1] / count) as u8);
                out.push((sums[2] / count) as u8);
                out.push((sums[3] / count) as u8);
            }
        }
    }
    Pixmap::from_vec(out, IntSize::from_wh(target_w, target_h)?)
}

/// Runs `f` with the decoded-image cache in bypass mode: existing entries
/// are still read (a recently rendered page's images are reused), but new
/// decodes are not stored.
pub fn with_image_cache_disabled<T>(f: impl FnOnce() -> T) -> T {
    IMAGE_CACHE_SKIP.with(|flag| {
        let previous = flag.replace(true);
        let result = f();
        flag.set(previous);
        result
    })
}

pub(crate) fn arc_addr<T>(value: Option<&Arc<T>>) -> usize {
    value.map_or(0, |value| Arc::as_ptr(value) as *const () as usize)
}

pub(crate) fn image_cache_key(
    image: &ImageData,
    ink: Option<InkPass>,
    ink_dest: usize,
    intent: u8,
    bpc: Bpc,
) -> ImageCacheKey {
    let (filter, globals) = match &image.filter {
        ImageFilter::Raw => (0u8, 0usize),
        ImageFilter::Dct => (1, 0),
        ImageFilter::Jbig2 { globals } => (
            2,
            globals
                .as_ref()
                .map_or(0, |value| Arc::as_ptr(value) as *const u8 as usize),
        ),
        ImageFilter::Jpx => (3, 0),
        ImageFilter::Ccitt { .. } => (4, 0),
    };
    let ccitt = match image.filter {
        ImageFilter::Ccitt {
            k,
            columns,
            black_is_1,
        } => (u32::from(k as u16) << 17) | (u32::from(columns) << 1) | u32::from(black_is_1),
        _ => 0,
    };
    ImageCacheKey {
        data: Arc::as_ptr(&image.data) as *const u8 as usize,
        data_len: image.data.len(),
        width: image.width,
        height: image.height,
        filter,
        globals,
        ccitt,
        bits: image.bits_per_component,
        color_space: image.color_space as u8,
        palette: image
            .palette
            .as_ref()
            .map_or(0, |value| Arc::as_ptr(value) as *const u8 as usize),
        cmyk_palette: image
            .cmyk_palette
            .as_ref()
            .map_or(0, |value| Arc::as_ptr(value) as *const u8 as usize),
        cmyk_palette_icc: arc_addr(image.cmyk_palette_icc.as_ref()),
        palette_icc: arc_addr(image.palette_icc.as_ref()),
        palette_src: arc_addr(image.palette_src.as_ref()),
        masks: image
            .mask_ranges
            .as_ref()
            .map_or(0, |value| Arc::as_ptr(value) as *const u8 as usize),
        decode: arc_addr(image.decode.as_ref()),
        smask: arc_addr(image.smask.as_ref()),
        mask_image: arc_addr(image.mask_image.as_ref()),
        matte: arc_addr(image.matte.as_ref()),
        icc: arc_addr(image.icc.as_ref()),
        ink_dest,
        ink: match ink {
            None => 0,
            Some(InkPass::Cmy) => 1,
            Some(InkPass::K) => 2,
        },
        intent,
        bpc: bpc.key(),
    }
}

/// Drops decoded images whose display list was released.  `decode_image_cached`
/// already ignores a dead weak key, but the pixels otherwise stay until the
/// budget evicts them; a viewer releasing pages wants that memory back.
pub fn prune_image_cache() {
    IMAGE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let dead: Vec<ImageCacheKey> = cache
            .entries
            .iter()
            .filter(|(_, entry)| entry.data.strong_count() == 0)
            .map(|(key, _)| *key)
            .collect();
        for key in dead {
            if let Some(entry) = cache.entries.remove(&key) {
                cache.bytes = cache.bytes.saturating_sub(entry.pixmap.data().len());
            }
        }
        let live: HashSet<ImageCacheKey> = cache.entries.keys().copied().collect();
        cache.order.retain(|key| live.contains(key));
    });
}

/// Bytes currently held by the decoded-image cache.
pub fn image_cache_bytes() -> usize {
    IMAGE_CACHE.with(|cache| cache.borrow().bytes)
}

/// Drops every decoded image.  Used when a document is closed.
pub fn clear_image_cache() {
    IMAGE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.entries.clear();
        cache.order.clear();
        cache.bytes = 0;
    });
}

pub(crate) fn decode_image_for_pass(
    image: &ImageData,
    ink: Option<InkPass>,
    intent: u8,
    bpc: Bpc,
) -> Option<Pixmap> {
    let dest = current_ink_dest();
    let link = match dest.as_deref() {
        Some(IccProfile::Cmyk(transform)) => Some(transform),
        _ => None,
    };
    match ink {
        Some(pass) if image.color_space == ImageColorSpace::Cmyk => {
            decode_image_cmyk_ink(image, pass, link, intent, bpc)
        }
        Some(pass)
            if image.color_space == ImageColorSpace::Indexed && image.cmyk_palette.is_some() =>
        {
            decode_indexed_cmyk_ink(image, pass, link, intent, bpc)
        }
        _ => decode_image(image, intent, bpc),
    }
}

/// Decodes a DeviceCMYK image directly into one ink pass.
///
/// The normal path converts each CMYK sample with pdfium's CMYK-to-sRGB
/// table, which is many-to-one; the pass needs the raw components so it can
/// paint their complement (ISO 32000-1 11.3.4/11.3.5.3, the same rule the
/// colour operators follow).  Only raw and JPEG streams are handled: an
/// /SMask, /Matte, ICC profile, palette or other filter is rejected by the
/// interpreter, so the group falls back whole rather than mixing spaces.
/// Maps one decoded CMYK sample into the ink group's space.  No image
/// profile, or the same profile, means the sample is already there; a
/// different profile is linked through the PCS (ISO 32000-1 11.6.6).  `None`
/// means the group profile cannot be a destination (no B2A), so the pass is
/// unusable.
pub(crate) fn ink_group_sample(
    image: &ImageData,
    components: [f32; 4],
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<[f32; 4]> {
    ink_link_sample(image.icc.as_deref(), components, dest, intent, bpc)
}

/// [ink_group_sample] for a codestream deeper than 8 bits; see
/// [ink_link_sample_f32].
pub(crate) fn ink_group_sample_f32(
    image: &ImageData,
    components: [f32; 4],
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<[f32; 4]> {
    ink_link_sample_f32(image.icc.as_deref(), components, dest, intent, bpc)
}

/// Float counterpart of [ink_link_sample] for a >8-bit CMYK codestream: the
/// whole PCS link stays in f32, so the destination B2A table sees the
/// source's extra bits instead of a tint already rounded to 8 bits.
pub(crate) fn ink_link_sample_f32(
    source: Option<&IccProfile>,
    components: [f32; 4],
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<[f32; 4]> {
    let Some(dest) = dest else {
        return Some(components);
    };
    let Some(IccProfile::Cmyk(source)) = source else {
        return Some(components);
    };
    if source == dest {
        return Some(components);
    }
    crate::cmyk_icc::CmykIccTransform::link_f32_with_policy(source, dest, &components, intent, bpc)
}

/// Maps a CMYK tint from a source profile into the group's CMYK space.  No
/// source profile, no destination, or the same profile means the tint is
/// already in the group's space; a destination without a B2A table is not a
/// usable space for this image, so the caller rejects the pass.
pub(crate) fn ink_link_sample(
    source: Option<&IccProfile>,
    components: [f32; 4],
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<[f32; 4]> {
    let Some(dest) = dest else {
        return Some(components);
    };
    let Some(IccProfile::Cmyk(source)) = source else {
        return Some(components);
    };
    if source == dest {
        return Some(components);
    }
    let sample = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mapped = crate::cmyk_icc::CmykIccTransform::link_with_policy(
        source,
        dest,
        [
            sample(components[0]),
            sample(components[1]),
            sample(components[2]),
            sample(components[3]),
        ],
        intent,
        bpc,
    )?;
    Some([
        f32::from(mapped[0]) / 255.0,
        f32::from(mapped[1]) / 255.0,
        f32::from(mapped[2]) / 255.0,
        f32::from(mapped[3]) / 255.0,
    ])
}

pub(crate) fn decode_image_cmyk_ink(
    image: &ImageData,
    pass: InkPass,
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<Pixmap> {
    if render_cancelled() {
        return None;
    }
    let matte = image.matte.as_deref().filter(|matte| matte.len() >= 4);
    let mask = if matte.is_some() {
        decode_image_mask_shared(image)
    } else {
        None
    };
    if matte.is_some() && mask.is_none() {
        return None;
    }
    let mut rgba = Vec::new();
    let (width, height) = match image.filter {
        ImageFilter::Raw => {
            let width = image.width as usize;
            let height = image.height as usize;
            let expected = width.checked_mul(height)?.checked_mul(4)?;
            if width == 0 || height == 0 || image.data.len() < expected {
                return None;
            }
            rgba.reserve(expected);
            for (chunk_index, chunk) in image.data[..expected]
                .chunks(4 * CANCEL_PIXELS_PER_CHECK)
                .enumerate()
            {
                if chunk_index != 0 && render_cancelled() {
                    return None;
                }
                let base = chunk_index * CANCEL_PIXELS_PER_CHECK;
                for (offset, sample) in chunk.chunks_exact(4).enumerate() {
                    let index = base + offset;
                    let mut components = [0.0f32; 4];
                    for (channel, value) in components.iter_mut().enumerate() {
                        *value = decoded_fraction(image, channel, u32::from(sample[channel]), 255);
                    }
                    if let Some(matte) = matte {
                        let alpha = mask_alpha(
                            mask.as_deref(),
                            index % width,
                            index / width,
                            width,
                            height,
                        );
                        components = unmatt(components, alpha, matte);
                    }
                    let Some(components) = ink_group_sample(image, components, dest, intent, bpc)
                    else {
                        return None;
                    };
                    push_ink_pixel(&mut rgba, pass, components);
                }
            }
            (width, height)
        }
        ImageFilter::Dct => {
            if render_cancelled() {
                return None;
            }
            let cap = image_decode_cap();
            let (pixels, width, height, format) =
                decode_jpeg(image.data.as_slice(), cap, image.lab).or_else(|| {
                    let width = u16::try_from(image.width).ok()?;
                    let height = u16::try_from(image.height).ok()?;
                    let patched = patch_jpeg_dimensions(image.data.as_slice(), width, height)?;
                    decode_jpeg(&patched, cap, image.lab)
                })?;
            if render_cancelled() {
                return None;
            }
            if format != jpeg_decoder::PixelFormat::CMYK32 {
                return None;
            }
            let adobe = jpeg_has_adobe_marker(image.data.as_slice());
            let width = width as usize;
            let height = height as usize;
            rgba.reserve(pixels.len());
            for (chunk_index, chunk) in pixels.chunks(4 * CANCEL_PIXELS_PER_CHECK).enumerate() {
                if chunk_index != 0 && render_cancelled() {
                    return None;
                }
                let base = chunk_index * CANCEL_PIXELS_PER_CHECK;
                for (offset, pixel) in chunk.chunks_exact(4).enumerate() {
                    let index = base + offset;
                    let raw = if adobe {
                        [
                            255 - pixel[0],
                            255 - pixel[1],
                            255 - pixel[2],
                            255 - pixel[3],
                        ]
                    } else {
                        [pixel[0], pixel[1], pixel[2], pixel[3]]
                    };
                    let mut components = [
                        f32::from(raw[0]) / 255.0,
                        f32::from(raw[1]) / 255.0,
                        f32::from(raw[2]) / 255.0,
                        f32::from(raw[3]) / 255.0,
                    ];
                    if let Some(matte) = matte {
                        let alpha = mask_alpha(
                            mask.as_deref(),
                            index % width,
                            index / width,
                            width,
                            height,
                        );
                        components = unmatt(components, alpha, matte);
                    }
                    let Some(components) = ink_group_sample(image, components, dest, intent, bpc)
                    else {
                        return None;
                    };
                    push_ink_pixel(&mut rgba, pass, components);
                }
            }
            (width, height)
        }
        ImageFilter::Jpx => {
            if render_cancelled() {
                return None;
            }
            let settings = hayro_jpeg2000::DecodeSettings::default();
            let jpx = hayro_jpeg2000::Image::new(image.data.as_slice(), &settings).ok()?;
            if render_cancelled() {
                return None;
            }
            if jpx.has_alpha() || jpx.color_space().num_channels() != 4 {
                return None;
            }
            let width = jpx.width() as usize;
            let height = jpx.height() as usize;
            let mut context = hayro_jpeg2000::DecoderContext::default();
            let _cancel = install_jpx_cancel_callback();
            let decoded = jpx.decode(&mut context).ok()?;
            if render_cancelled() {
                return None;
            }
            // A >8-bit codestream feeds the ink group as f32 fractions.  With
            // no link the tints keep the codestream's precision all the way to
            // the ink byte, instead of the extra bits an 8-bit view rounds off.
            let wide = decoded.components().iter().any(|c| c.bit_depth() > 8);
            if wide {
                let samples = decoded.data_u16();
                if width == 0 || height == 0 || samples.len() < width * height * 4 {
                    return None;
                }
                for (chunk_index, chunk) in samples.chunks(4 * CANCEL_PIXELS_PER_CHECK).enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return None;
                    }
                    let base = chunk_index * CANCEL_PIXELS_PER_CHECK;
                    for (offset, pixel) in chunk.chunks_exact(4).enumerate() {
                        let index = base + offset;
                        let mut components = [
                            f32::from(pixel[0]) / 65535.0,
                            f32::from(pixel[1]) / 65535.0,
                            f32::from(pixel[2]) / 65535.0,
                            f32::from(pixel[3]) / 65535.0,
                        ];
                        if let Some(matte) = matte {
                            let alpha = mask_alpha(
                                mask.as_deref(),
                                index % width,
                                index / width,
                                width,
                                height,
                            );
                            components = unmatt(components, alpha, matte);
                        }
                        let Some(components) =
                            ink_group_sample_f32(image, components, dest, intent, bpc)
                        else {
                            return None;
                        };
                        push_ink_pixel(&mut rgba, pass, components);
                    }
                }
                (width, height)
            } else {
                let samples = decoded.data_u8();
                if width == 0 || height == 0 || samples.len() < width * height * 4 {
                    return None;
                }
                for (chunk_index, chunk) in samples.chunks(4 * CANCEL_PIXELS_PER_CHECK).enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return None;
                    }
                    let base = chunk_index * CANCEL_PIXELS_PER_CHECK;
                    for (offset, pixel) in chunk.chunks_exact(4).enumerate() {
                        let index = base + offset;
                        let mut components = [
                            f32::from(pixel[0]) / 255.0,
                            f32::from(pixel[1]) / 255.0,
                            f32::from(pixel[2]) / 255.0,
                            f32::from(pixel[3]) / 255.0,
                        ];
                        if let Some(matte) = matte {
                            let alpha = mask_alpha(
                                mask.as_deref(),
                                index % width,
                                index / width,
                                width,
                                height,
                            );
                            components = unmatt(components, alpha, matte);
                        }
                        let Some(components) =
                            ink_group_sample(image, components, dest, intent, bpc)
                        else {
                            return None;
                        };
                        push_ink_pixel(&mut rgba, pass, components);
                    }
                }
                (width, height)
            }
        }
        _ => return None,
    };
    let size = IntSize::from_wh(width as u32, height as u32)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap as usize {
            return downsample_pixmap(&pixmap, cap);
        }
    }
    Some(pixmap)
}

/// Indexed CMYK: the samples are palette indices; look each one up for its
/// four tints and paint the ink pass.  Only raw 8-bit indices are handled.
pub(crate) fn decode_indexed_cmyk_ink(
    image: &ImageData,
    pass: InkPass,
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<Pixmap> {
    if image.bits_per_component != 8 || !matches!(image.filter, ImageFilter::Raw) {
        return None;
    }
    let palette = image.cmyk_palette.as_deref()?;
    let palette_icc = image.cmyk_palette_icc.as_deref();
    let width = image.width as usize;
    let height = image.height as usize;
    let expected = width.checked_mul(height)?;
    if width == 0 || height == 0 || image.data.len() < expected {
        return None;
    }
    if render_cancelled() {
        return None;
    }
    let mut rgba = Vec::with_capacity(expected * 4);
    for (chunk_index, chunk) in image.data[..expected]
        .chunks(CANCEL_PIXELS_PER_CHECK)
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return None;
        }
        for sample in chunk {
            let tint = *palette.get(usize::from(*sample))?;
            let components = [
                f32::from(tint[0]) / 255.0,
                f32::from(tint[1]) / 255.0,
                f32::from(tint[2]) / 255.0,
                f32::from(tint[3]) / 255.0,
            ];
            // An Indexed image whose CMYK base is an /ICCBased profile lives in
            // that profile's space; a group with a different profile links each
            // palette tint through the PCS (ISO 32000-1 11.6.6).  A destination
            // with no B2A table rejects the pass so the group falls back whole.
            let components = ink_link_sample(palette_icc, components, dest, intent, bpc)?;
            push_ink_pixel(&mut rgba, pass, components);
        }
    }
    let size = IntSize::from_wh(width as u32, height as u32)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap as usize {
            return downsample_pixmap(&pixmap, cap);
        }
    }
    Some(pixmap)
}

pub(crate) fn mask_alpha(
    mask: Option<&Pixmap>,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
) -> f32 {
    let Some(mask) = mask else {
        return 1.0;
    };
    let mask_width = mask.width().max(1) as usize;
    let mask_height = mask.height().max(1) as usize;
    let sx = (x * mask_width / width.max(1)).min(mask_width - 1);
    let sy = (y * mask_height / height.max(1)).min(mask_height - 1);
    let offset = (sy * mask_width + sx) * 4;
    f32::from(mask.data()[offset]) / 255.0
}

pub(crate) fn unmatt(components: [f32; 4], alpha: f32, matte: &[f32]) -> [f32; 4] {
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    let mut out = [0.0f32; 4];
    for (index, value) in out.iter_mut().enumerate() {
        *value = ((components[index] - (1.0 - alpha) * matte[index]) / alpha).clamp(0.0, 1.0);
    }
    out
}

pub(crate) fn push_ink_pixel(rgba: &mut Vec<u8>, pass: InkPass, components: [f32; 4]) {
    let component = |index: usize| components[index].clamp(0.0, 1.0);
    let color = match pass {
        InkPass::Cmy => [
            (1.0 - component(0)) * 255.0,
            (1.0 - component(1)) * 255.0,
            (1.0 - component(2)) * 255.0,
        ],
        InkPass::K => {
            let value = (1.0 - component(3)) * 255.0;
            [value, value, value]
        }
    };
    rgba.extend_from_slice(&[
        color[0].round() as u8,
        color[1].round() as u8,
        color[2].round() as u8,
        255,
    ]);
}

pub(crate) fn decode_image_cached(
    image: &ImageData,
    ink: Option<InkPass>,
    intent: u8,
    bpc: Bpc,
) -> Option<Arc<Pixmap>> {
    // A capped decode is smaller than the cached full-resolution pixmap;
    // never read the full version (wrong size for the thumbnail) and never
    // store the small one over the full-res entry.
    if image_decode_cap().is_some() {
        return decode_image_for_pass(image, ink, intent, bpc).map(Arc::new);
    }
    let dest = current_ink_dest();
    let key = image_cache_key(
        image,
        ink,
        dest.as_ref()
            .map_or(0, |profile| Arc::as_ptr(profile) as usize),
        intent,
        bpc,
    );
    let hit = IMAGE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let hit = cache.entries.get(&key).and_then(|entry| {
            // The address in `key` may have been recycled by a different
            // document; only a still-live source buffer makes the hit valid.
            entry.data.upgrade().map(|_| entry.pixmap.clone())
        });
        // Do not rewrite the eviction order on a hit.  A page can reference
        // thousands of images and a zoom re-walks them all; the old
        // `order.retain(...) + push_back` made every hit O(cache size), so a
        // 12k-image page spent seconds in the cache on each re-render.
        // Eviction is now insertion-order (FIFO); it is only a performance
        // cache, and the bounded budget still holds.
        if hit.is_none() && cache.entries.remove(&key).is_some() {
            // Stale entry: drop it so it cannot grow the budget forever.
            cache.order.retain(|entry| *entry != key);
        }
        hit
    });
    if hit.is_some() {
        return hit;
    }
    let pixmap = Arc::new(decode_image_for_pass(image, ink, intent, bpc)?);
    let bytes = pixmap.data().len();
    let data = Arc::downgrade(&image.data);
    // Very large images stay uncached: one of them would exceed the budget
    // and evict everything else.  Thumbnail renders skip the cache entirely
    // so a sidebar sweep cannot evict the page-render working set.
    if bytes <= image_cache_budget() / 2 && !IMAGE_CACHE_SKIP.with(Cell::get) {
        IMAGE_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            while cache.bytes.saturating_add(bytes) > image_cache_budget() {
                let Some(oldest) = cache.order.pop_front() else {
                    break;
                };
                if let Some(old) = cache.entries.remove(&oldest) {
                    cache.bytes = cache.bytes.saturating_sub(old.pixmap.data().len());
                }
            }
            if cache
                .entries
                .insert(
                    key,
                    ImageCacheEntry {
                        pixmap: pixmap.clone(),
                        data,
                    },
                )
                .is_none()
            {
                cache.bytes += bytes;
                cache.order.push_back(key);
            }
        });
    }
    Some(pixmap)
}

/// Hard per-image decode budget in RGBA bytes.  A single embedded image
/// larger than this is skipped instead of decoded: a 10000x10000 photo
/// embedded in a letter-size page decodes to a 400 MB transient that
/// spikes the reader's RSS past any sane bound (the fuzz campaign's
/// load/render OOM findings, 2026-11-11).  pdfium draws such images when
/// the host allocator allows; the bounded-memory reader skips them 鈥?the
/// drawn page shows white where the image would be.
pub const IMAGE_DECODE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

/// Pixel-area cap: 64M pixels, i.e. exactly the RGBA size of
/// [`IMAGE_DECODE_BUDGET_BYTES`].  A hi-res scan (bug_898443's 5100x6600 RGB
/// page image) still produces a full RGBA bitmap in the caller even though
/// the staged DCT path bounds decoder transients; capping at 32M dropped
/// that page to white even though pdfium and the checked-in golden draw it.
/// The byte budget remains the primary guard; this cap only bounds decoder
/// transients for wide component formats (CMYK32 doubles the transient).
pub const IMAGE_DECODE_MAX_PIXELS: u64 = 64 << 20;

pub(crate) static OVERSIZED_IMAGES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Images skipped because they exceed the decode budget since the last
/// reset_render_diagnostics().  These are the silent white blocks the reader
/// used to produce; hosts can surface the counter as a warning.
pub fn oversized_image_skips() -> u64 {
    OVERSIZED_IMAGES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Clear the diagnostics counters (call before a render pass).
pub fn reset_render_diagnostics() {
    OVERSIZED_IMAGES.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn image_decode_over_budget(bytes: u64, pixels: u64) -> bool {
    let over = bytes > IMAGE_DECODE_BUDGET_BYTES || pixels > IMAGE_DECODE_MAX_PIXELS;
    if over {
        OVERSIZED_IMAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    over
}

/// The declared component count of the base image 鈥?the /Matte validity
/// gate compares the matte array length against this (pdfium
/// CPDF_DIB::StartLoadMask, cpdf_dib.cpp:880: `pMatte->size() == components_`).
pub(crate) fn image_component_count(image: &ImageData) -> usize {
    match image.color_space {
        ImageColorSpace::Gray | ImageColorSpace::Indexed => 1,
        ImageColorSpace::Rgb => 3,
        ImageColorSpace::Cmyk => 4,
    }
}

/// The base image with no /SMask or /Matte compositing: the pixels the
/// masked-image renderer stretches independently (pdfium
/// DrawMaskedImage, cpdf_imagerenderer.cpp:379-427 renders the image and
/// the mask as two separate stretch passes over the device rect).
pub(crate) fn decode_image_base(image: &ImageData, intent: u8, bpc: Bpc) -> Option<Pixmap> {
    if render_cancelled() {
        return None;
    }
    let bytes = u64::from(image.width) * u64::from(image.height) * 4;
    let pixels = u64::from(image.width) * u64::from(image.height);
    if image_decode_over_budget(bytes, pixels) {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba(image, intent, bpc)?;
    // Decoders emit straight alpha; fold it like decode_image does.  Most
    // images have no alpha source at all, so skip scanning the whole buffer
    // when the colour decoder is known to produce alpha 255.
    let may_have_alpha =
        image.image_mask || image.mask_ranges.is_some() || matches!(image.filter, ImageFilter::Jpx);
    if may_have_alpha
        && !each_rgba_cancellable(&mut rgba, |pixel| {
            let alpha = pixel[3] as u16;
            if alpha != 255 {
                for channel in &mut pixel[..3] {
                    *channel = (u16::from(*channel) * alpha / 255) as u8;
                }
            }
        })
    {
        return None;
    }
    let size = IntSize::from_wh(width, height)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap {
            return downsample_pixmap(&pixmap, cap);
        }
    }
    Some(pixmap)
}

/// Whether decoding `smask` can only ever produce opaque pixels, so its
/// decoded pixmap is identical to the cached `/SMask` gray image and can be
/// shared through the image cache instead of decoded per draw.
fn smask_pixels_always_opaque(smask: &ImageData) -> bool {
    !smask.image_mask
        && smask.smask.is_none()
        && smask.mask_image.is_none()
        && smask.matte.is_none()
        && smask.mask_ranges.is_none()
        && !matches!(smask.filter, ImageFilter::Jpx)
}

/// The /SMask as an opaque gray pixmap (the mask renderer stretches it
/// like an image and the composite reads its red channel as the alpha).
pub(crate) fn decode_image_mask_shared(image: &ImageData) -> Option<Arc<Pixmap>> {
    if render_cancelled() {
        return None;
    }
    let smask = image.smask.as_ref()?;
    if smask_pixels_always_opaque(smask) {
        return decode_image_cached(smask, None, 0, Bpc::Off);
    }
    let bytes = u64::from(smask.width) * u64::from(smask.height) * 4;
    let pixels = u64::from(smask.width) * u64::from(smask.height);
    if image_decode_over_budget(bytes, pixels) {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba(smask, 0, Bpc::Off)?;
    // Gray decoders fill rgb equally; force full opacity so the mask byte
    // rides unchanged through the stretch.
    if !each_rgba_cancellable(&mut rgba, |pixel| pixel[3] = 255) {
        return None;
    }
    let size = IntSize::from_wh(width, height)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    let pixmap = if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap {
            downsample_pixmap(&pixmap, cap)?
        } else {
            pixmap
        }
    } else {
        pixmap
    };
    Some(Arc::new(pixmap))
}

/// Renders a masked image into a device-space layer of its own and knocks
/// the mask into the alpha with DestinationIn.  Returns the layer and its
/// top-left corner, or None when the image has no mask or the quad misses
/// the canvas.  Destination-resolution masking is what pdf.js does with
/// destination-in on an offscreen canvas.
pub(crate) fn masked_layer(
    canvas: &tiny_skia::PixmapMut<'_>,
    base: tiny_skia::PixmapRef<'_>,
    image: &ImageData,
    image_transform: Transform,
) -> Option<(i32, i32, ScratchPixmap)> {
    if render_cancelled() {
        return None;
    }
    if image.smask.is_none() && image.mask_image.is_none() {
        return None;
    }
    let mask = mask_alpha_pixmap_scratch(image)?;
    if render_cancelled() {
        return None;
    }
    // image_transform maps the source pixel grid, so the quad is the pixel
    // rectangle - not the unit square, which would be one pixel.
    let width = base.width() as f32;
    let height = base.height() as f32;
    let mut corners = [
        tiny_skia::Point::from_xy(0.0, 0.0),
        tiny_skia::Point::from_xy(width, 0.0),
        tiny_skia::Point::from_xy(width, height),
        tiny_skia::Point::from_xy(0.0, height),
    ];
    for corner in &mut corners {
        image_transform.map_point(corner);
    }
    let min_x = corners.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
    let max_x = corners
        .iter()
        .map(|p| p.x)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_y = corners.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let max_y = corners
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let left = min_x.floor().max(0.0);
    let top = min_y.floor().max(0.0);
    let right = max_x.ceil().min(canvas.width() as f32);
    let bottom = max_y.ceil().min(canvas.height() as f32);
    if right <= left || bottom <= top {
        return None;
    }
    let width = (right - left) as u32;
    let height = (bottom - top) as u32;
    let mut layer = ScratchPixmap::take(width, height)?;
    let shifted = image_transform.post_concat(Transform::from_translate(-left, -top));
    layer.draw_pixmap(
        0,
        0,
        base,
        &PixmapPaint {
            opacity: 1.0,
            blend_mode: tiny_skia::BlendMode::SourceOver,
            quality: tiny_skia::FilterQuality::Bilinear,
        },
        shifted,
        None,
    );
    layer.draw_pixmap(
        0,
        0,
        mask.as_ref(),
        &PixmapPaint {
            opacity: 1.0,
            blend_mode: tiny_skia::BlendMode::DestinationIn,
            quality: tiny_skia::FilterQuality::Bilinear,
        },
        shifted,
        None,
    );
    if render_cancelled() {
        return None;
    }
    Some((left as i32, top as i32, layer))
}

/// The image's mask as an alpha-only pixmap: DestinationIn reads the source
/// alpha, so an /SMask's gray and a /Mask's polarity both ride there.
pub(crate) fn mask_alpha_pixmap_scratch(image: &ImageData) -> Option<ScratchPixmap> {
    let smask = image.smask.is_some();
    if smask {
        let source = decode_image_mask_shared(image)?;
        let mut out = ScratchPixmap::take_uncleared(source.width(), source.height())?;
        let (src_pixels, _) = source.data().as_chunks::<4>();
        let (dst_pixels, _) = out.data_mut().as_chunks_mut::<4>();
        for (chunk_index, (dst_chunk, src_chunk)) in dst_pixels
            .chunks_mut(CANCEL_PIXELS_PER_CHECK)
            .zip(src_pixels.chunks(CANCEL_PIXELS_PER_CHECK))
            .enumerate()
        {
            if chunk_index != 0 && render_cancelled() {
                return None;
            }
            for (dst, src) in dst_chunk.iter_mut().zip(src_chunk) {
                let alpha = src[0];
                *dst = [0, 0, 0, alpha];
            }
        }
        Some(out)
    } else {
        let source = decode_stencil_pixels(image.mask_image.as_ref()?)?;
        let mut out = ScratchPixmap::take_uncleared(source.width(), source.height())?;
        let (src_pixels, _) = source.data().as_chunks::<4>();
        let (dst_pixels, _) = out.data_mut().as_chunks_mut::<4>();
        for (chunk_index, (dst_chunk, src_chunk)) in dst_pixels
            .chunks_mut(CANCEL_PIXELS_PER_CHECK)
            .zip(src_pixels.chunks(CANCEL_PIXELS_PER_CHECK))
            .enumerate()
        {
            if chunk_index != 0 && render_cancelled() {
                return None;
            }
            for (dst, src) in dst_chunk.iter_mut().zip(src_chunk) {
                let alpha = src[3];
                *dst = [0, 0, 0, alpha];
            }
        }
        Some(out)
    }
}

#[cfg(test)]
pub(crate) fn mask_alpha_pixmap(image: &ImageData) -> Option<Pixmap> {
    mask_alpha_pixmap_scratch(image).map(ScratchPixmap::into_pixmap)
}

/// Multiplies a premultiplied RGBA pixmap by its /SMask at source
/// resolution.  The mask sample is the gray the decoder wrote into rgb
/// (decode_image_mask_shared forces alpha to 255).  Returns None when there
/// is no mask or the mask grid differs, where the caller keeps the unmasked
/// pixels.
#[cfg(test)]
pub(crate) fn apply_source_smask(base: &Pixmap, image: &ImageData) -> Option<Pixmap> {
    apply_source_smask_scratch(base, image).map(ScratchPixmap::into_pixmap)
}

pub(crate) fn apply_source_smask_scratch(
    base: &Pixmap,
    image: &ImageData,
) -> Option<ScratchPixmap> {
    if render_cancelled() {
        return None;
    }
    let mask = decode_image_mask_shared(image)?;
    if mask.width() != base.width() || mask.height() != base.height() {
        return None;
    }
    let mut out = ScratchPixmap::take_uncleared(base.width(), base.height())?;
    out.data_mut().copy_from_slice(base.data());
    for (chunk_index, (dst_chunk, src_chunk)) in out
        .data_mut()
        .as_chunks_mut::<4>()
        .0
        .chunks_mut(CANCEL_PIXELS_PER_CHECK)
        .zip(
            mask.data()
                .as_chunks::<4>()
                .0
                .chunks(CANCEL_PIXELS_PER_CHECK),
        )
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return None;
        }
        for (dst, src) in dst_chunk.iter_mut().zip(src_chunk) {
            let factor = f32::from(src[0]) / 255.0;
            for channel in dst.iter_mut() {
                *channel = (f32::from(*channel) * factor).round() as u8;
            }
        }
    }
    Some(out)
}

/// Draws an /SMask image the way pdfium's DrawMaskedImage does: stretch
/// the base image and the mask to the device rect independently, unblend
/// /Matte per device pixel against the stretched mask byte, then composite
/// the mask as the alpha channel and blit.  Returns `true` when it painted
/// and `false` when the caller must fall back to the generic path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_smask_image_exact(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    image: &ImageData,
    ink: Option<InkPass>,
    intent: u8,
    bpc: Bpc,
    dest_left: f32,
    dest_top: f32,
    dest_w: u32,
    dest_h: u32,
    interpolate: bool,
    alpha: f32,
    blend: crate::BlendMode,
    blit_transform: Transform,
    mask: Option<&Mask>,
) -> bool {
    if render_cancelled() {
        return false;
    }
    // A DeviceCMYK image in a CMYK group decodes straight into that pass;
    // its /SMask is an alpha plane and does not depend on the colour space.
    // With no pass this path still needs the *base* pixels (the mask is
    // stretched separately below, so decode_image's source-resolution
    // compositing must not run first).
    let dest = current_ink_dest();
    let link = match dest.as_deref() {
        Some(IccProfile::Cmyk(transform)) => Some(transform),
        _ => None,
    };
    let base = match ink {
        Some(pass) => decode_image_cmyk_ink(image, pass, link, intent, bpc),
        None => decode_image_base(image, intent, bpc),
    };
    let Some(base) = base else {
        return false;
    };
    // The mask source: an /SMask rides as luminosity (gray = alpha); a
    // /Mask stencil inverts (a 0 sample paints, ISO 32000-1 8.9.6.4).
    enum MaskSource {
        Luminosity,
        Stencil,
    }
    let (mask_pixels, mask_source): (Option<Arc<Pixmap>>, MaskSource) = if image.smask.is_some() {
        (decode_image_mask_shared(image), MaskSource::Luminosity)
    } else {
        (
            image
                .mask_image
                .as_ref()
                .and_then(|stencil| decode_stencil_pixels(stencil))
                .map(Arc::new),
            MaskSource::Stencil,
        )
    };
    let Some(mask_pixels) = mask_pixels else {
        return false;
    };
    let stretch = |pixmap: &Pixmap| -> Option<ScratchPixmap> {
        if render_cancelled() {
            return None;
        }
        match pdfium_stretch_scratch(pixmap.as_ref(), dest_w, dest_h, interpolate) {
            Some(resampled) => Some(resampled),
            // The stretch's None is the 1:1 passthrough; the caller's rect
            // is at least 1x1, so a None with mismatched sizes cannot
            // happen 鈥?clone keeps the exact pixels.
            None => {
                if pixmap.width() == dest_w && pixmap.height() == dest_h {
                    let mut copy = ScratchPixmap::take_uncleared(dest_w, dest_h)?;
                    copy.data_mut().copy_from_slice(pixmap.data());
                    Some(copy)
                } else {
                    None
                }
            }
        }
    };
    let Some(stretched_base) = stretch(&base) else {
        return false;
    };
    let Some(stretched_mask) = stretch(mask_pixels.as_ref()) else {
        return false;
    };
    let mut out = stretched_base;
    // /Matte validity (pdfium cpdf_dib.cpp:880): the array must have as
    // many components as the BASE image's colour space; anything else
    // disables the matte entirely.
    let matte = if matches!(mask_source, MaskSource::Stencil) {
        None
    } else {
        image
            .matte
            .as_ref()
            .filter(|matte| matte.len() == image_component_count(image))
            .map(|matte| {
                matte_rgb(image, matte, intent, bpc)
                    .map(|value| value.round().clamp(0.0, 255.0) as i32)
            })
    };
    let base_data = out.data_mut().as_chunks_mut::<4>().0;
    let mask_data = stretched_mask.data().as_chunks::<4>().0;
    let alpha255 = (alpha.clamp(0.0, 1.0) * 255.0).round() as u32;
    for (chunk_index, (base_chunk, mask_chunk)) in base_data
        .chunks_mut(CANCEL_PIXELS_PER_CHECK)
        .zip(mask_data.chunks(CANCEL_PIXELS_PER_CHECK))
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return false;
        }
        for (pixel, mask_pixel) in base_chunk.iter_mut().zip(mask_chunk) {
            // The mask renders as gray; the red channel is the alpha byte.
            let mask_ref = match mask_source {
                MaskSource::Luminosity => i32::from(mask_pixel[0]),
                // pdfium's stencil-mask DIBs decode a 1 bit to the opaque
                // byte (the alpha rides the decoded gray directly).
                // The stencil decode carries the polarity in the alpha channel
                // (a 0 sample paints -> opaque).
                MaskSource::Stencil => i32::from(mask_pixel[3]),
            };
            if mask_ref != 0 {
                if let Some([matte_r, matte_g, matte_b]) = matte {
                    // pdfium's integer unblend (cpdf_imagerenderer.cpp:306-311):
                    // orig = (stretched - matte) * 255 / mask_ref + matte,
                    // truncated int division, clamped back to a byte.
                    let orig_b = (i32::from(pixel[2]) - matte_b) * 255 / mask_ref + matte_b;
                    let orig_g = (i32::from(pixel[1]) - matte_g) * 255 / mask_ref + matte_g;
                    let orig_r = (i32::from(pixel[0]) - matte_r) * 255 / mask_ref + matte_r;
                    pixel[2] = orig_b.clamp(0, 255) as u8;
                    pixel[1] = orig_g.clamp(0, 255) as u8;
                    pixel[0] = orig_r.clamp(0, 255) as u8;
                }
            }
            // MultiplyAlphaMask then MultiplyAlpha (cpdf_imagerenderer.cpp:424-425).
            let straight = (mask_ref as u32 * alpha255) / 255;
            pixel[3] = straight as u8;
            // The pixmap is premultiplied: fold the straight colour down.
            for channel in &mut pixel[..3] {
                *channel = (u32::from(*channel) * straight / 255) as u8;
            }
        }
    }
    if render_cancelled() {
        return false;
    }
    canvas.draw_pixmap(
        0,
        0,
        out.as_ref(),
        &PixmapPaint {
            opacity: 1.0,
            blend_mode: blend_mode(blend),
            quality: if interpolate {
                tiny_skia::FilterQuality::Bilinear
            } else {
                tiny_skia::FilterQuality::Nearest
            },
        },
        blit_transform,
        mask,
    );
    true
}

/// The 1:1 blit transform for a rect-sized pixmap with source-axis flips.
pub(crate) fn flip_transform(
    flip_x: bool,
    flip_y: bool,
    dest_left: f32,
    dest_top: f32,
    dest_w: u32,
    dest_h: u32,
) -> Transform {
    let (sx, tx) = if flip_x {
        (-1.0, dest_left + dest_w as f32)
    } else {
        (1.0, dest_left)
    };
    let (sy, ty) = if flip_y {
        (-1.0, dest_top + dest_h as f32)
    } else {
        (1.0, dest_top)
    };
    Transform::from_row(sx, 0.0, 0.0, sy, tx, ty)
}

/// A /Mask stencil as an opaque gray pixmap; the caller inverts the byte
/// into the alpha (a 0 sample paints).
pub(crate) fn decode_stencil_pixels(stencil: &ImageData) -> Option<Pixmap> {
    if render_cancelled() {
        return None;
    }
    let bytes = u64::from(stencil.width) * u64::from(stencil.height) * 4;
    let pixels = u64::from(stencil.width) * u64::from(stencil.height);
    if image_decode_over_budget(bytes, pixels) {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba(stencil, 0, Bpc::Off)?;
    // The stencil decode already carries the polarity in the alpha channel
    // (a 0 sample paints -> alpha 255); the rgb bytes are white filler.
    let size = IntSize::from_wh(width, height)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap {
            return downsample_pixmap(&pixmap, cap);
        }
    }
    Some(pixmap)
}

/// Decodes an image XObject to straight (unpremultiplied) RGBA8, applying the
/// same codec, `/Decode`, colour, `/SMask`, `/Mask` and `/Matte` steps the
/// rasteriser runs before it premultiplies for tiny-skia.  This is the single
/// image-decoding path: callers that need pixels outside a page render (for
/// example image extraction) use it instead of their own decoder.
fn apply_mask_samples(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    mask: &[u8],
    mask_width: u32,
    mask_height: u32,
    use_alpha_channel: bool,
) -> bool {
    const X_CHUNK: usize = 4096;
    let width = width as usize;
    let mask_width = mask_width as usize;
    for y in 0..height as usize {
        if y & 15 == 0 && render_cancelled() {
            return false;
        }
        let my = (y as u64 * u64::from(mask_height) / u64::from(height)) as usize;
        let mask_row = my * mask_width;
        let row_base = y * width;
        for x_start in (0..width).step_by(X_CHUNK) {
            if x_start != 0 && render_cancelled() {
                return false;
            }
            let x_end = (x_start + X_CHUNK).min(width);
            for x in x_start..x_end {
                let mx = (x as u64 * mask_width as u64 / width as u64) as usize;
                let mask_index = (mask_row + mx) * 4;
                let alpha = if use_alpha_channel {
                    u32::from(mask[mask_index + 3])
                } else {
                    u32::from(mask[mask_index])
                };
                let index = (row_base + x) * 4;
                rgba[index + 3] = ((u32::from(rgba[index + 3]) * alpha) / 255) as u8;
            }
        }
    }
    true
}

pub fn decode_image_pixels(image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    // The budget check runs before any allocation, from the declared
    // dimensions alone: w*h*4 with u64 math (the corrupt-dims corpus has
    // inputs declaring near-u32 sizes that would overflow u32 math).
    // Byte budget on DECLARED RGBA size AND a pixel-area cap: decoder
    // internals allocate 2-3x the RGBA size (16-bit CMYK decodes to 8
    // bytes/pixel before conversion), so a declared-256MB image can peak
    // past 500MB inside the decoder.
    let bytes = u64::from(image.width) * u64::from(image.height) * 4;
    let pixels = u64::from(image.width) * u64::from(image.height);
    if image_decode_over_budget(bytes, pixels) {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba(image, intent, bpc)?;
    if let Some(smask) = &image.smask {
        let (mask_width, mask_height, mask) = decode_image_rgba(smask, intent, bpc)?;
        if !apply_mask_samples(
            &mut rgba,
            width,
            height,
            &mask,
            mask_width,
            mask_height,
            false,
        ) {
            return None;
        }
    } else if let Some(stencil) = &image.mask_image {
        // A /Mask stencil: the decoded alpha already encodes the stencil
        // polarity (a 0 sample paints).
        let (mask_width, mask_height, mask) = decode_image_rgba(stencil, intent, bpc)?;
        if !apply_mask_samples(
            &mut rgba,
            width,
            height,
            &mask,
            mask_width,
            mask_height,
            true,
        ) {
            return None;
        }
    }
    if let Some(matte) = &image.matte {
        // The `/SMask /Matte` colour is in the parent image's colour space
        // and the decoded samples are preblended with the mask alpha.  Undo
        // the preblend before tiny-skia premultiplies: pdfium
        // cpdf_imagerenderer.cpp:292-312; pdf.js image.js:737-772 (an
        // alpha of 0 is treated as white paper).
        let matte_rgb = matte_rgb(image, matte, intent, bpc);
        if !each_rgba_cancellable(&mut rgba, |pixel| {
            let alpha = u32::from(pixel[3]);
            if alpha == 0 {
                pixel[..3].copy_from_slice(&[255, 255, 255]);
                return;
            }
            for (channel, matte) in pixel[..3].iter_mut().zip(matte_rgb) {
                let value = (f32::from(*channel) - matte) * 255.0 / alpha as f32 + matte;
                *channel = value.clamp(0.0, 255.0).round() as u8;
            }
        }) {
            return None;
        }
    }
    Some((width, height, rgba))
}

pub(crate) fn decode_image(image: &ImageData, intent: u8, bpc: Bpc) -> Option<Pixmap> {
    if render_cancelled() {
        return None;
    }
    let (width, height, mut rgba) = decode_image_pixels(image, intent, bpc)?;
    // tiny-skia bitmaps are premultiplied.  Decoders emit straight alpha, so
    // fold the colour channels down here; with an /SMask the alpha can be
    // partial and an unpremultiplied source composites as garbage.  Skip the
    // full pass for the common opaque base decode.
    let may_have_alpha = image.smask.is_some()
        || image.mask_image.is_some()
        || image.matte.is_some()
        || image.image_mask
        || image.mask_ranges.is_some()
        || matches!(image.filter, ImageFilter::Jpx);
    if may_have_alpha
        && !each_rgba_cancellable(&mut rgba, |pixel| {
            let alpha = pixel[3] as u16;
            if alpha != 255 {
                for channel in &mut pixel[..3] {
                    *channel = (u16::from(*channel) * alpha / 255) as u8;
                }
            }
        })
    {
        return None;
    }
    let size = IntSize::from_wh(width, height)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    // The cap applies after /SMask and /Matte compositing so every
    // component is downsampled consistently, and only when set: page
    // renders never set it, so their pixels are identical.
    if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap {
            return downsample_pixmap(&pixmap, cap);
        }
    }
    Some(pixmap)
}

pub(crate) fn decode_image_rgba(
    image: &ImageData,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba_inner(image, intent, bpc)?;
    // A >8-bit JPX codestream in a space [decode_jpx_image_rgba] can convert
    // without an 8-bit table arrives here already in sRGB; running the byte
    // hooks below would quantise and convert it a second time.
    let jpx_wide = jpx_is_wide(image);
    // Image codecs return 8-bit samples; apply /Decode to Gray/RGB results
    // after the codec so inverting arrays work for DCT/JPX too.  CMYK was
    // already converted; Indexed does not use a codec.
    // Raw and Ccitt already sample through `decoded_fraction`, so applying
    // /Decode here would invert them a second time.
    if !jpx_wide
        && !matches!(image.filter, ImageFilter::Raw | ImageFilter::Ccitt { .. })
        && image.decode.is_some()
        && matches!(
            image.color_space,
            ImageColorSpace::Gray | ImageColorSpace::Rgb
        )
    {
        let components = if image.color_space == ImageColorSpace::Gray {
            1
        } else {
            3
        };
        if !each_rgba_cancellable(&mut rgba, |pixel| {
            for (component, channel) in pixel[..components].iter_mut().enumerate() {
                let (minimum, maximum_value) = decode_bounds(image, component, 255);
                let raw = f32::from(*channel) / 255.0;
                *channel = ((minimum + raw * (maximum_value - minimum)).clamp(0.0, 1.0) * 255.0)
                    .round() as u8;
            }
            // A gray sample fills all three channels; the decode above only
            // walked the first one, so copy it across or the pixel turns cyan
            // (r decoded, g/b still the pre-decode luminance).
            if components == 1 {
                pixel[1] = pixel[0];
                pixel[2] = pixel[0];
            }
        }) {
            return None;
        }
    }
    if let Some(ranges) = &image.mask_ranges {
        if !matches!(image.filter, ImageFilter::Raw)
            && image.smask.is_none()
            && matches!(
                image.color_space,
                ImageColorSpace::Gray | ImageColorSpace::Rgb
            )
            && ranges.len() >= 2
        {
            let components = if image.color_space == ImageColorSpace::Gray {
                1
            } else {
                3
            };
            if !each_rgba_cancellable(&mut rgba, |pixel| {
                let masked = pixel[..components]
                    .iter()
                    .enumerate()
                    .all(|(component, channel)| {
                        let value = i64::from(*channel);
                        let low = ranges[component * 2].clamp(0, 255);
                        let high = ranges[component * 2 + 1].clamp(0, 255);
                        low <= value && value <= high
                    });
                if masked {
                    pixel[3] = 0;
                }
            }) {
                return None;
            }
        }
    }
    if image.lab && !jpx_wide {
        // 8-bit Lab samples use the default Decode ranges (L 0..100,
        // a*/b* -128..127), ISO 32000-1 Table 89.
        if !each_rgba_cancellable(&mut rgba, |pixel| {
            let lightness = f32::from(pixel[0]) / 255.0 * 100.0;
            let astar = f32::from(pixel[1]) / 255.0 * 255.0 - 128.0;
            let bstar = f32::from(pixel[2]) / 255.0 * 255.0 - 128.0;
            let rgb = crate::icc::lab_to_srgb(lightness, astar, bstar);
            pixel[0] = (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
            pixel[1] = (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
            pixel[2] = (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        }) {
            return None;
        }
    }
    // A gray image carries the profile's kTRC here.  The 16-bit raw path
    // applied it while decoding to keep the extra precision; every other
    // path (8-bit raw, DCT, JPX) applies it once, after decode.
    let gray_applied_inside =
        jpx_wide || (image.filter == ImageFilter::Raw && image.bits_per_component > 8);
    if image.color_space == ImageColorSpace::Gray && !gray_applied_inside {
        if let Some(IccProfile::Gray(profile)) = image.icc.as_deref() {
            if !each_rgba_cancellable(&mut rgba, |pixel| {
                let rgb = profile.apply_with_policy(pixel[0], intent, bpc);
                pixel[..3].copy_from_slice(&rgb);
            }) {
                return None;
            }
        }
    }
    if !jpx_wide {
        if let Some(IccProfile::CalRgb(transform)) = image.icc.as_deref() {
            if !each_rgba_cancellable(&mut rgba, |pixel| {
                let rgb = transform.apply([
                    f32::from(pixel[0]) / 255.0,
                    f32::from(pixel[1]) / 255.0,
                    f32::from(pixel[2]) / 255.0,
                ]);
                pixel[0] = (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                pixel[1] = (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                pixel[2] = (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
            }) {
                return None;
            }
        }
    }
    if let Some(IccProfile::Rgb(profile)) = image.icc.as_deref() {
        if !jpx_wide
            && !each_rgba_cancellable(&mut rgba, |pixel| {
                let rgb = profile.apply_with_policy([pixel[0], pixel[1], pixel[2]], intent, bpc);
                pixel[..3].copy_from_slice(&rgb);
            })
        {
            return None;
        }
    }
    Some((width, height, rgba))
}

/// Converts one CMYK sample to RGB.  A four-channel `/ICCBased` profile takes
/// precedence over the device conversion, matching how a three-channel
/// profile replaces the device RGB space.
pub(crate) fn cmyk_rgb(image: &ImageData, cmyk: [u8; 4], intent: u8, bpc: Bpc) -> [u8; 3] {
    match image.icc.as_deref() {
        Some(IccProfile::Cmyk(profile)) => profile.apply_with_policy(cmyk, intent, bpc),
        _ => crate::cmyk::to_rgb(cmyk[0], cmyk[1], cmyk[2], cmyk[3]),
    }
}

pub(crate) fn decode_image_rgba_inner(
    image: &ImageData,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
    match image.filter {
        ImageFilter::Dct => decode_dct_image_rgba(image, intent, bpc),
        ImageFilter::Jbig2 { ref globals } => {
            decode_jbig2_image_rgba(image, globals.as_ref().map(|data| data.as_slice()))
        }
        ImageFilter::Jpx => decode_jpx_image_rgba(image, intent, bpc),
        ImageFilter::Ccitt {
            k,
            columns,
            black_is_1,
        } => decode_ccitt_image_rgba(image, k, columns, black_is_1),
        ImageFilter::Raw => decode_raw_image_rgba(image, intent, bpc),
    }
}

/// Decodes CCITT Group 4 fax data and hands the unpacked 1-bit rows to the
/// raw decoder, so `/Decode`, `/ImageMask` and the colour-space rules apply
/// exactly as they do for an uncompressed bilevel image.
///
/// Only Group 4 (`/K` < 0) is decoded.  PDF also allows one- and
/// two-dimensional Group 3, which pdfium decodes in the same module; until
/// that lands a Group 3 image draws nothing rather than a bitmap built from
/// its still-compressed bytes.
pub(crate) fn decode_ccitt_image_rgba(
    image: &ImageData,
    k: i16,
    columns: u16,
    black_is_1: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    let bits = decode_ccitt_bits(image, k, columns, black_is_1)?;
    let mut raw = image.clone();
    raw.data = Arc::new(bits);
    raw.filter = ImageFilter::Raw;
    decode_raw_image_rgba(&raw, 0, Bpc::Off)
}

/// Runs the Group 4 decoder and packs the transition lists into 1-bit rows,
/// black = 0 (the PDF convention) unless `/BlackIs1` inverts them.
pub(crate) fn decode_ccitt_bits(
    image: &ImageData,
    k: i16,
    columns: u16,
    black_is_1: bool,
) -> Option<Vec<u8>> {
    let width = if columns != 0 {
        usize::from(columns)
    } else {
        usize::try_from(image.width).ok()?
    };
    let height = usize::try_from(image.height).ok()?;
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return None;
    }
    let row_bytes = width.div_ceil(8);
    if (row_bytes * height) as u64 > IMAGE_DECODE_BUDGET_BYTES {
        return None;
    }
    // White rows are the rest state: a stream that ends early leaves the
    // remaining rows blank, as pdfium's decoder does.
    if render_cancelled() {
        return None;
    }
    let mut out = vec![0xffu8; row_bytes * height];
    if k >= 0 {
        if k == 0 {
            decode_ccitt_group3_bits(image, width, height, row_bytes, &mut out)?;
        } else {
            decode_ccitt_group3_mixed_bits(image, width, height, row_bytes, &mut out)?;
        }
        if render_cancelled() {
            return None;
        }
        if black_is_1 {
            for chunk in out.chunks_mut(CANCEL_PIXELS_PER_CHECK) {
                if render_cancelled() {
                    return None;
                }
                for byte in chunk {
                    *byte = !*byte;
                }
            }
        }
        return Some(out);
    }
    let mut row_index = 0usize;
    let mut cancelled = false;
    let mut line = |transitions: &[u16]| {
        if cancelled || row_index >= height {
            return;
        }
        if row_index & 15 == 0 && render_cancelled() {
            cancelled = true;
            return;
        }
        paint_ccitt_row(&mut out, row_index, row_bytes, width, transitions);
        row_index += 1;
    };
    let mut source = image.data.iter().copied();
    let mut cancelled_input = false;
    let mut bytes_until_cancel_check = 0u8;
    let mut input = std::iter::from_fn(|| {
        if bytes_until_cancel_check == 0 && render_cancelled() {
            cancelled_input = true;
            return None;
        }
        bytes_until_cancel_check = bytes_until_cancel_check.wrapping_add(1) & 63;
        source.next()
    });
    let result = fax::decoder::decode_g4(&mut input, width as u16, Some(height as u16), &mut line);
    if cancelled_input || cancelled || render_cancelled() {
        return None;
    }
    result?;
    if black_is_1 {
        for chunk in out.chunks_mut(CANCEL_PIXELS_PER_CHECK) {
            if render_cancelled() {
                return None;
            }
            for byte in chunk {
                *byte = !*byte;
            }
        }
    }
    Some(out)
}

struct CcittTransitions<'a> {
    edges: &'a [u16],
    pos: usize,
}

impl<'a> CcittTransitions<'a> {
    fn new(edges: &'a [u16]) -> Self {
        Self { edges, pos: 0 }
    }

    fn seek_back(&mut self, start: u16) {
        self.pos = self.pos.min(self.edges.len().saturating_sub(1));
        while self.pos > 0 && start < self.edges[self.pos - 1] {
            self.pos -= 1;
        }
    }

    fn next_color(&mut self, start: u16, color: fax::Color, start_of_row: bool) -> Option<u16> {
        if start_of_row {
            if color == fax::Color::Black {
                self.pos = 1;
                return self.edges.first().copied();
            }
            self.pos = 2;
            return self.edges.get(1).copied();
        }
        while self.pos < self.edges.len() {
            if self.edges[self.pos] <= start {
                self.pos += 1;
                continue;
            }
            if (self.pos % 2 == 0) != (color == fax::Color::Black) {
                self.pos += 1;
            }
            break;
        }
        if self.pos < self.edges.len() {
            let value = self.edges[self.pos];
            self.pos += 1;
            Some(value)
        } else {
            None
        }
    }

    fn next(&mut self) -> Option<u16> {
        let value = self.edges.get(self.pos).copied();
        if value.is_some() {
            self.pos += 1;
        }
        value
    }
}

fn ccitt_colored_run(reader: &mut impl fax::BitReader, color: fax::Color) -> Option<u16> {
    let mut total = 0u32;
    loop {
        let part = match color {
            fax::Color::Black => fax::maps::black::decode(reader)?,
            fax::Color::White => fax::maps::white::decode(reader)?,
        };
        total = total.saturating_add(u32::from(part));
        if part < 64 {
            return Some(total.min(u32::from(u16::MAX)) as u16);
        }
    }
}

fn consume_ccitt_eol(reader: &mut impl fax::BitReader) -> Option<()> {
    use fax::BitReader as _;
    let mut fill = 0usize;
    while reader.peek(12) != Some(1) {
        if reader.peek(1) == Some(0) && fill < 64 {
            reader.consume(1).ok()?;
            fill += 1;
        } else {
            return None;
        }
    }
    reader.consume(12).ok()
}

fn decode_ccitt_group3_mixed_bits(
    image: &ImageData,
    width: usize,
    height: usize,
    row_bytes: usize,
    out: &mut [u8],
) -> Option<()> {
    use fax::BitReader as _;
    if render_cancelled() || image.data.is_empty() {
        return None;
    }
    let input = image
        .data
        .iter()
        .copied()
        .chain(std::iter::repeat(0u8).take(2))
        .map(Ok::<u8, std::convert::Infallible>);
    let mut reader = fax::ByteReader::new(input).ok()?;
    let mut reference: Vec<u16> = Vec::new();
    let mut current: Vec<u16> = Vec::new();
    for row_index in 0..height {
        if render_cancelled() {
            return None;
        }
        let mut eol_fill = 0usize;
        while reader.peek(12) != Some(1) {
            if reader.peek(1) == Some(0) && eol_fill < 64 {
                reader.consume(1).ok()?;
                eol_fill += 1;
            } else {
                return None;
            }
        }
        reader.consume(12).ok()?;
        if reader.peek(12) == Some(1) {
            return Some(());
        }
        let tag = reader.peek(1)?;
        reader.consume(1).ok()?;
        current.clear();
        if tag == 1 {
            let mut x = 0usize;
            let mut black = false;
            let mut codes = 0usize;
            while x < width {
                let mut run = 0u32;
                loop {
                    let part = if black {
                        fax::maps::black::decode(&mut reader)?
                    } else {
                        fax::maps::white::decode(&mut reader)?
                    };
                    run = run.saturating_add(u32::from(part));
                    if part < 64 {
                        break;
                    }
                }
                x = x.saturating_add(run as usize);
                current.push(x.min(width) as u16);
                black = !black;
                codes += 1;
                if codes > width + 16 {
                    return None;
                }
            }
        } else {
            let mut transitions = CcittTransitions::new(&reference);
            let mut a0 = 0u16;
            let mut color = fax::Color::White;
            let mut start_of_row = true;
            loop {
                let mode = fax::maps::mode::decode(&mut reader)?;
                match mode {
                    fax::maps::Mode::Pass => {
                        if start_of_row && color == fax::Color::White {
                            transitions.pos += 1;
                        } else {
                            transitions.next_color(a0, !color, false)?;
                        }
                        if let Some(b2) = transitions.next() {
                            a0 = b2;
                        }
                    }
                    fax::maps::Mode::Vertical(delta) => {
                        let b1 = transitions
                            .next_color(a0, !color, start_of_row)
                            .unwrap_or(width as u16);
                        let a1 = i32::from(b1) + i32::from(delta);
                        if a1 < 0 {
                            return None;
                        }
                        let a1 = a1 as u16;
                        if usize::from(a1) >= width {
                            break;
                        }
                        current.push(a1);
                        color = !color;
                        a0 = a1;
                        if delta < 0 {
                            transitions.seek_back(a0);
                        }
                    }
                    fax::maps::Mode::Horizontal => {
                        let a0a1 = ccitt_colored_run(&mut reader, color)?;
                        let a1a2 = ccitt_colored_run(&mut reader, !color)?;
                        let a1 = a0.saturating_add(a0a1);
                        let a2 = a1.saturating_add(a1a2);
                        current.push(a1);
                        if usize::from(a2) >= width {
                            break;
                        }
                        current.push(a2);
                        a0 = a2;
                    }
                    fax::maps::Mode::Extension => return None,
                    fax::maps::Mode::EOF => return Some(()),
                }
                start_of_row = false;
                if usize::from(a0) >= width {
                    break;
                }
            }
        }
        paint_ccitt_row(out, row_index, row_bytes, width, &current);
        std::mem::swap(&mut reference, &mut current);
    }
    Some(())
}

fn paint_ccitt_row(
    out: &mut [u8],
    row_index: usize,
    row_bytes: usize,
    width: usize,
    transitions: &[u16],
) {
    let row = &mut out[row_index * row_bytes..(row_index + 1) * row_bytes];
    let mut black = false;
    let mut start = 0usize;
    for &position in transitions {
        let position = usize::from(position).min(width);
        if black {
            clear_row_bits(row, start, position);
        }
        black = !black;
        start = position;
    }
    if black {
        clear_row_bits(row, start, width);
    }
}

/// Decodes one-dimensional Group 3 rows (T.4 1D, `/K 0`).  A stream may be
/// framed by EOL codes before each row or carry bare width-delimited rows
/// when `/EndOfLine` is false; the first EOL decides which layout is in use.
fn decode_ccitt_group3_bits(
    image: &ImageData,
    width: usize,
    height: usize,
    row_bytes: usize,
    out: &mut [u8],
) -> Option<()> {
    use fax::BitReader as _;
    if render_cancelled() || image.data.is_empty() {
        return None;
    }
    let input = image
        .data
        .iter()
        .copied()
        .chain(std::iter::repeat(0u8).take(2))
        .map(Ok::<u8, std::convert::Infallible>);
    let mut reader = fax::ByteReader::new(input).ok()?;
    let eol_framed = reader.peek(12) == Some(1);
    if eol_framed {
        reader.consume(12).ok()?;
    }
    let mut transitions: Vec<u16> = Vec::new();
    for row_index in 0..height {
        if render_cancelled() {
            return None;
        }
        if reader.peek(1).is_none() {
            return Some(());
        }
        transitions.clear();
        let mut x = 0usize;
        let mut black = false;
        let mut codes = 0usize;
        while x < width {
            let mut run = 0u32;
            loop {
                let part = if black {
                    fax::maps::black::decode(&mut reader)?
                } else {
                    fax::maps::white::decode(&mut reader)?
                };
                run = run.saturating_add(u32::from(part));
                if part < 64 {
                    break;
                }
            }
            x = x.saturating_add(run as usize);
            transitions.push(x.min(width) as u16);
            black = !black;
            codes += 1;
            if codes > width + 16 {
                return None;
            }
        }
        paint_ccitt_row(out, row_index, row_bytes, width, &transitions);
        if row_index + 1 < height && eol_framed {
            let mut fill = 0usize;
            while reader.peek(12) != Some(1) {
                if reader.peek(1) == Some(0) && fill < 16 {
                    reader.consume(1).ok()?;
                    fill += 1;
                } else {
                    return None;
                }
            }
            reader.consume(12).ok()?;
        }
    }
    Some(())
}

/// Clears (paints) the bits in `start..end` of one 1-bit row.
pub(crate) fn clear_row_bits(row: &mut [u8], start: usize, end: usize) {
    for x in start..end {
        if let Some(byte) = row.get_mut(x / 8) {
            *byte &= !(0x80 >> (x % 8));
        }
    }
}

pub(crate) fn decode_jpeg(
    data: &[u8],
    cap: Option<u32>,
    raw_components: bool,
) -> Option<(Vec<u8>, u16, u16, jpeg_decoder::PixelFormat)> {
    if render_cancelled() {
        return None;
    }
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
    decoder.set_cancel_callback(render_cancelled);
    if raw_components {
        // A Lab image stores L/a/b in the three JPEG components; converting
        // them as YCbCr would corrupt the samples before the Lab transform.
        // pdfium keeps the raw components for a non-RGB colour space.
        // RGB is the decoder's raw-component copy path; None panics for a
        // three-component JPEG in jpeg-decoder 0.3.
        decoder.set_color_transform(jpeg_decoder::ColorTransform::RGB);
    }
    // Thumbnail paths set a decode cap; request it as the target bound so
    // the decoder picks the finest IDCT scale (1/2..1/8) whose dimensions
    // stay within the cap.  When even 1/8 is larger than the cap the decoder
    // returns that small image and the cap post-pass downsamples it further.
    if let Some(cap) = cap {
        let _ = decoder.scale_to_fit(
            u16::try_from(cap).unwrap_or(u16::MAX),
            u16::try_from(cap).unwrap_or(u16::MAX),
        );
    }
    let pixels = decoder.decode().ok()?;
    if render_cancelled() {
        return None;
    }
    let info = decoder.info()?;
    Some((pixels, info.width, info.height, info.pixel_format))
}

/// Micro-batch height used when staging DCT output in bands.
const DCT_BAND_ROWS: u16 = 64;

/// Large images use the vendored decoder's row-band path: MCU-row strips
/// are IDCT'd into a rolling window and converted to RGBA band by band, so
/// no full-size component plane or codec output buffer is materialised.
const DCT_STAGED_MIN_PIXELS: u64 = 1 << 20;

fn decode_jpeg_with_bands(
    data: &[u8],
    cap: Option<u32>,
    raw_components: bool,
    band_rows: u16,
    mut visit: impl FnMut(jpeg_decoder::Band<'_>, u16, u16, jpeg_decoder::PixelFormat) -> bool,
) -> Result<(u16, u16, jpeg_decoder::PixelFormat), jpeg_decoder::Error> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
    decoder.set_cancel_callback(render_cancelled);
    if raw_components {
        decoder.set_color_transform(jpeg_decoder::ColorTransform::RGB);
    }
    if let Some(cap) = cap {
        decoder.scale_to_fit(
            u16::try_from(cap).unwrap_or(u16::MAX),
            u16::try_from(cap).unwrap_or(u16::MAX),
        )?;
    } else {
        decoder.read_info()?;
    }
    let info = decoder
        .info()
        .ok_or_else(|| jpeg_decoder::Error::Format("JPEG info missing after header".to_owned()))?;
    decoder.decode_with_bands(band_rows, |band| {
        visit(band, info.width, info.height, info.pixel_format)
    })?;
    let info = decoder
        .info()
        .ok_or_else(|| jpeg_decoder::Error::Format("JPEG info missing after decode".to_owned()))?;
    Ok((info.width, info.height, info.pixel_format))
}

/// Some writers leave a bogus 65535 height in the JPEG SOF while the PDF
/// image dictionary states the real dimensions.  libjpeg clamps to the
/// declared size; `jpeg-decoder` rejects the stream.  Rewrite the SOF
/// dimensions and retry, matching pdfium's recovery path.
pub(crate) fn patch_jpeg_dimensions(data: &[u8], width: u16, height: u16) -> Option<Vec<u8>> {
    if data.len() < 4 || data[..2] != [0xFF, 0xD8] {
        return None;
    }
    let mut offset = 2;
    while offset + 4 <= data.len() {
        if data[offset] != 0xFF {
            return None;
        }
        let marker = data[offset + 1];
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            offset += 2;
            continue;
        }
        if marker == 0xD9 || marker == 0xDA {
            return None;
        }
        let length = u16::from_be_bytes([data[offset + 2], data[offset + 3]]) as usize;
        if length < 2 || offset + 2 + length > data.len() {
            return None;
        }
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof {
            if length < 8 {
                return None;
            }
            let mut patched = data.to_vec();
            patched[offset + 5..offset + 7].copy_from_slice(&height.to_be_bytes());
            patched[offset + 7..offset + 9].copy_from_slice(&width.to_be_bytes());
            return Some(patched);
        }
        offset += 2 + length;
    }
    None
}

/// True when the JPEG carries an Adobe APP14 segment.  Such files store
/// CMYK samples inverted (Adobe technical note 5116, "CMYK and YCCK").
pub(crate) fn jpeg_has_adobe_marker(data: &[u8]) -> bool {
    let mut offset = 2usize;
    while offset + 4 <= data.len() {
        if data[offset] != 0xFF {
            return false;
        }
        let marker = data[offset + 1];
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            offset += 2;
            continue;
        }
        if marker == 0xD9 || marker == 0xDA {
            return false;
        }
        let length = u16::from_be_bytes([data[offset + 2], data[offset + 3]]) as usize;
        if length < 2 || offset + 2 + length > data.len() {
            return false;
        }
        if marker == 0xEE {
            let segment = &data[offset + 4..offset + 2 + length];
            if segment.starts_with(b"Adobe") {
                return true;
            }
        }
        offset += 2 + length;
    }
    false
}

pub(crate) fn decode_dct_image_rgba(
    image: &ImageData,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    let cap = image_decode_cap();
    let declared_pixels = u64::from(image.width) * u64::from(image.height);
    let high_precision = jpeg_precision(image.data.as_slice()).filter(|precision| *precision > 8);
    let decode_cap = if high_precision.is_some() { None } else { cap };
    if high_precision.is_none() && declared_pixels >= DCT_STAGED_MIN_PIXELS {
        match decode_dct_rgba_staged(image, image.data.as_slice(), cap, intent, bpc) {
            Ok((width, height, rgba)) => {
                return Some((u32::from(width), u32::from(height), rgba));
            }
            Err(jpeg_decoder::Error::Cancelled) => return None,
            Err(jpeg_decoder::Error::Unsupported(_)) => {}
            Err(_) => {
                if let (Ok(width), Ok(height)) =
                    (u16::try_from(image.width), u16::try_from(image.height))
                {
                    if let Some(patched) =
                        patch_jpeg_dimensions(image.data.as_slice(), width, height)
                    {
                        match decode_dct_rgba_staged(image, &patched, cap, intent, bpc) {
                            Ok((width, height, rgba)) => {
                                return Some((u32::from(width), u32::from(height), rgba));
                            }
                            Err(jpeg_decoder::Error::Cancelled) => return None,
                            Err(jpeg_decoder::Error::Unsupported(_)) => {}
                            Err(_) => {}
                        }
                    }
                }
                if render_cancelled() {
                    return None;
                }
            }
        }
    }
    let (pixels, width, height, pixel_format) =
        decode_jpeg(image.data.as_slice(), decode_cap, image.lab).or_else(|| {
            let width = u16::try_from(image.width).ok()?;
            let height = u16::try_from(image.height).ok()?;
            let patched = patch_jpeg_dimensions(image.data.as_slice(), width, height)?;
            decode_jpeg(&patched, decode_cap, image.lab)
        })?;
    let adobe = matches!(pixel_format, jpeg_decoder::PixelFormat::CMYK32)
        && jpeg_has_adobe_marker(image.data.as_slice());
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    let appended = if let Some(precision) = high_precision {
        append_dct_high_precision_rgba(
            image,
            &pixels,
            pixel_format,
            adobe,
            intent,
            bpc,
            precision,
            &mut rgba,
        )
    } else {
        append_dct_rgba_band(image, &pixels, pixel_format, adobe, intent, bpc, &mut rgba)
    };
    if !appended {
        return None;
    }
    if high_precision.is_some() {
        if let (Some(cap), Some(_)) = (cap, high_precision) {
            if u32::from(width).max(u32::from(height)) > cap {
                let pixmap = Pixmap::from_vec(
                    rgba,
                    IntSize::from_wh(u32::from(width), u32::from(height))?,
                )?;
                let small = downsample_pixmap(&pixmap, cap)?;
                return Some((small.width(), small.height(), small.data().to_vec()));
            }
        }
    }
    Some((u32::from(width), u32::from(height), rgba))
}

fn jpeg_precision(data: &[u8]) -> Option<u8> {
    let mut index = 2usize;
    while index + 4 <= data.len() {
        if data[index] != 0xFF {
            index += 1;
            continue;
        }
        let marker = data[index + 1];
        index += 2;
        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if marker == 0xDA || index + 2 > data.len() {
            break;
        }
        let length = usize::from(u16::from_be_bytes([data[index], data[index + 1]]));
        if length < 2 || index + length > data.len() {
            break;
        }
        if matches!(
            marker,
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD | 0xCE | 0xCF
        ) {
            return data.get(index + 2).copied();
        }
        index += length;
    }
    None
}

fn append_dct_high_precision_rgba(
    image: &ImageData,
    pixels: &[u8],
    pixel_format: jpeg_decoder::PixelFormat,
    adobe: bool,
    intent: u8,
    bpc: Bpc,
    precision: u8,
    rgba: &mut Vec<u8>,
) -> bool {
    if render_cancelled() {
        return false;
    }
    let channels = match pixel_format {
        jpeg_decoder::PixelFormat::L16 => 1usize,
        jpeg_decoder::PixelFormat::RGB24 => 3usize,
        jpeg_decoder::PixelFormat::CMYK32 => 4usize,
        _ => return false,
    };
    let stride = channels * 2;
    if !pixels.len().is_multiple_of(stride) {
        return false;
    }
    let shift = precision.saturating_sub(8) as u32;
    let sample = |bytes: &[u8], channel: usize| -> u8 {
        let offset = channel * 2;
        let value = u32::from(u16::from_ne_bytes([bytes[offset], bytes[offset + 1]]));
        (value >> shift).min(255) as u8
    };
    for (chunk_index, chunk) in pixels.chunks(stride * CANCEL_PIXELS_PER_CHECK).enumerate() {
        if chunk_index != 0 && render_cancelled() {
            return false;
        }
        for pixel in chunk.chunks_exact(stride) {
            match channels {
                1 => {
                    let gray = sample(pixel, 0);
                    rgba.extend_from_slice(&[gray, gray, gray, 255]);
                }
                3 => {
                    rgba.extend_from_slice(&[
                        sample(pixel, 0),
                        sample(pixel, 1),
                        sample(pixel, 2),
                        255,
                    ]);
                }
                _ => {
                    let (c, m, y, k) = if adobe {
                        (
                            255 - sample(pixel, 0),
                            255 - sample(pixel, 1),
                            255 - sample(pixel, 2),
                            255 - sample(pixel, 3),
                        )
                    } else {
                        (
                            sample(pixel, 0),
                            sample(pixel, 1),
                            sample(pixel, 2),
                            sample(pixel, 3),
                        )
                    };
                    let rgb = cmyk_rgb(image, [c, m, y, k], intent, bpc);
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
        }
    }
    true
}

fn decode_dct_rgba_staged(
    image: &ImageData,
    data: &[u8],
    cap: Option<u32>,
    intent: u8,
    bpc: Bpc,
) -> Result<(u16, u16, Vec<u8>), jpeg_decoder::Error> {
    let adobe = jpeg_has_adobe_marker(data);
    let mut rgba = Vec::new();
    let mut reserved = false;
    let (width, height, _) = decode_jpeg_with_bands(
        data,
        cap,
        image.lab,
        DCT_BAND_ROWS,
        |band, width, height, format| {
            if !reserved {
                rgba.reserve(width as usize * height as usize * 4);
                reserved = true;
            }
            if render_cancelled() {
                return false;
            }
            append_dct_rgba_band(image, band.data, format, adobe, intent, bpc, &mut rgba)
        },
    )?;
    Ok((width, height, rgba))
}

fn append_dct_rgba_band(
    image: &ImageData,
    pixels: &[u8],
    pixel_format: jpeg_decoder::PixelFormat,
    adobe: bool,
    intent: u8,
    bpc: Bpc,
    rgba: &mut Vec<u8>,
) -> bool {
    if render_cancelled() {
        return false;
    }
    match pixel_format {
        jpeg_decoder::PixelFormat::L8 => {
            for (chunk_index, chunk) in pixels.chunks(CANCEL_PIXELS_PER_CHECK).enumerate() {
                if chunk_index != 0 && render_cancelled() {
                    return false;
                }
                for &value in chunk {
                    rgba.extend_from_slice(&[value, value, value, 255]);
                }
            }
        }
        jpeg_decoder::PixelFormat::RGB24 => {
            for (chunk_index, chunk) in pixels.chunks(3 * CANCEL_PIXELS_PER_CHECK).enumerate() {
                if chunk_index != 0 && render_cancelled() {
                    return false;
                }
                for pixel in chunk.chunks_exact(3) {
                    rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
                }
            }
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            // Adobe CMYK JPEGs store the samples inverted (libjpeg flips them
            // when it writes JCS_CMYK; pdfium's scanline decoder relies on
            // that, libjpeg_scanline_decoder.cpp:119).  jpeg-decoder returns
            // the raw bytes on the ColorTransform::RGB path we use, so undo
            // the inversion here before the CMYK -> RGB conversion.
            for (chunk_index, chunk) in pixels.chunks(4 * CANCEL_PIXELS_PER_CHECK).enumerate() {
                if chunk_index != 0 && render_cancelled() {
                    return false;
                }
                for pixel in chunk.chunks_exact(4) {
                    let (c, m, y, k) = if adobe {
                        (
                            255 - pixel[0],
                            255 - pixel[1],
                            255 - pixel[2],
                            255 - pixel[3],
                        )
                    } else {
                        (pixel[0], pixel[1], pixel[2], pixel[3])
                    };
                    let rgb = cmyk_rgb(image, [c, m, y, k], intent, bpc);
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
        }
        jpeg_decoder::PixelFormat::L16 => {
            // Lossless 16-bit samples come out as native-endian u16 grayscale.
            for (chunk_index, chunk) in pixels.chunks(2 * CANCEL_PIXELS_PER_CHECK).enumerate() {
                if chunk_index != 0 && render_cancelled() {
                    return false;
                }
                for sample in chunk.chunks_exact(2) {
                    let value = u16::from_ne_bytes([sample[0], sample[1]]);
                    let gray = (value >> 8) as u8;
                    rgba.extend_from_slice(&[gray, gray, gray, 255]);
                }
            }
        }
    }
    true
}

pub(crate) fn decode_jbig2_image_rgba(
    image: &ImageData,
    globals_data: Option<&[u8]>,
) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    const JBIG2_CANCEL_STRIDE: usize = 1 << 20;
    struct GrayDecoder {
        data: Vec<u8>,
        position: usize,
        next_cancel_check: usize,
        cancelled: bool,
        mask_alpha: Option<[u8; 2]>,
    }

    impl GrayDecoder {
        fn byte(&self, black: bool) -> u8 {
            match self.mask_alpha {
                // black=true is PDF sample 0 (as in the gray mapping below),
                // which paints under the default /Decode [0 1].
                Some(lut) => lut[usize::from(!black)],
                None => {
                    if black {
                        0
                    } else {
                        255
                    }
                }
            }
        }
    }

    impl hayro_jbig2::Decoder for GrayDecoder {
        fn push_pixel(&mut self, black: bool) {
            if self.position >= self.next_cancel_check {
                if render_cancelled() {
                    self.cancelled = true;
                }
                self.next_cancel_check = self.position.saturating_add(JBIG2_CANCEL_STRIDE);
            }
            if self.cancelled {
                self.position += 1;
                return;
            }
            let value = self.byte(black);
            if let Some(slot) = self.data.get_mut(self.position) {
                *slot = value;
            }
            self.position += 1;
        }

        fn push_pixel_chunk(&mut self, black: bool, chunk_count: u32) {
            let count = chunk_count as usize * 8;
            if self.position >= self.next_cancel_check {
                if render_cancelled() {
                    self.cancelled = true;
                }
                self.next_cancel_check = self.position.saturating_add(JBIG2_CANCEL_STRIDE);
            }
            if !self.cancelled {
                let start = self.position.min(self.data.len());
                let end = self.position.saturating_add(count).min(self.data.len());
                let value = self.byte(black);
                self.data[start..end].fill(value);
            }
            self.position += count;
        }

        fn next_line(&mut self) {
            if render_cancelled() {
                self.cancelled = true;
            }
        }
    }

    // JBIG2 writes black=true for ink; a PDF /ImageMask paints where the
    // decoded sample is 0 (after /Decode), so the mask polarity is the
    // inverse of the gray picture.  Reflect /Decode [1 0] through the same
    // fraction helper as the raw decoder.
    let mask_alpha = if image.image_mask {
        let mut lut = [0u8; 2];
        for (sample, slot) in lut.iter_mut().enumerate() {
            let fraction = decoded_fraction(image, 0, sample as u32, 1);
            *slot = ((1.0 - fraction).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        Some(lut)
    } else {
        None
    };
    let settings = hayro_jbig2::DecodeSettings::default();
    let globals = match globals_data {
        Some(data) => Some(hayro_jbig2::Globals::new(data, &settings).ok()?),
        None => None,
    };
    let page = hayro_jbig2::Page::new_embedded_with_size(
        image.data.as_slice(),
        globals.as_ref(),
        &settings,
        Some(image.width),
        Some(image.height),
    )
    .ok()?;
    let width = page.width();
    let height = page.height();
    if width == 0 || height == 0 {
        return None;
    }
    if render_cancelled() {
        return None;
    }
    let mut decoder = GrayDecoder {
        data: vec![255; width as usize * height as usize],
        position: 0,
        next_cancel_check: JBIG2_CANCEL_STRIDE,
        cancelled: false,
        mask_alpha,
    };
    page.decode(&mut decoder).ok()?;
    if decoder.cancelled || render_cancelled() {
        return None;
    }
    let mut rgba = Vec::with_capacity(decoder.data.len() * 4);
    for (chunk_index, chunk) in decoder.data.chunks(CANCEL_PIXELS_PER_CHECK).enumerate() {
        if chunk_index != 0 && render_cancelled() {
            return None;
        }
        if mask_alpha.is_some() {
            for &alpha in chunk {
                rgba.extend_from_slice(&[255, 255, 255, alpha]);
            }
        } else {
            for &value in chunk {
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
    }
    Some((width, height, rgba))
}

/// The component precision declared by a JPX codestream's SIZ marker.  PDF
/// leaves `/BitsPerComponent` optional for JPX (ISO 32000-1 Table 89), so the
/// codestream, not the image dictionary, says how many bits the samples carry.
struct JpxCancelGuard;

impl Drop for JpxCancelGuard {
    fn drop(&mut self) {
        hayro_jpeg2000::set_cancel_callback(None);
    }
}

fn install_jpx_cancel_callback() -> JpxCancelGuard {
    hayro_jpeg2000::set_cancel_callback(Some(Box::new(render_cancelled)));
    JpxCancelGuard
}

pub fn jpx_original_bit_depth(data: &[u8]) -> Option<u8> {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(data, &settings).ok()?;
    Some(jpx.original_bit_depth())
}

/// Whether a codestream deeper than 8 bits is converted to sRGB inside
/// [decode_jpx_image_rgba], before the byte-oriented hooks in
/// [decode_image_rgba] would quantise it.  Only the spaces whose conversion
/// can take f32 samples qualify; an Indexed palette and a device CMYK without
/// a profile keep the u8 path.
pub(crate) fn jpx_wide_colour(image: &ImageData, deep: bool) -> bool {
    deep && matches!(
        (image.color_space, image.icc.as_deref()),
        (ImageColorSpace::Gray, None)
            | (ImageColorSpace::Gray, Some(IccProfile::Gray(_)))
            | (ImageColorSpace::Rgb, None)
            | (ImageColorSpace::Rgb, Some(IccProfile::Rgb(_)))
            | (ImageColorSpace::Rgb, Some(IccProfile::CalRgb(_)))
            | (ImageColorSpace::Cmyk, Some(IccProfile::Cmyk(_)))
    )
}

/// [jpx_wide_colour] for an image whose codestream has not been parsed yet.
pub(crate) fn jpx_is_wide(image: &ImageData) -> bool {
    image.filter == ImageFilter::Jpx
        && jpx_original_bit_depth(image.data.as_slice()).is_some_and(|bits| bits > 8)
        && jpx_wide_colour(image, true)
}

pub(crate) fn decode_jpx_image_rgba(
    image: &ImageData,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(image.data.as_slice(), &settings).ok()?;
    if render_cancelled() {
        return None;
    }
    let width = jpx.width();
    let height = jpx.height();
    let components = jpx.color_space().num_channels() as usize;
    let has_alpha = jpx.has_alpha();
    let channels = components + usize::from(has_alpha);
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let _cancel = install_jpx_cancel_callback();
    let decoded = jpx.decode(&mut context).ok()?;
    if render_cancelled() {
        return None;
    }
    // A codestream deeper than 8 bits keeps its extra precision: the colour
    // conversion runs on f32 fractions instead of samples that were already
    // quantised to 8 bits.  This covers a Gray/CMYK/RGB profile, device RGB,
    // a CalRGB shaper and a Lab image (the byte hooks in decode_image_rgba
    // skip these cases when [jpx_is_wide] is true).
    if jpx_wide_colour(
        image,
        decoded.components().iter().any(|c| c.bit_depth() > 8),
    ) {
        let samples = decoded.data_u16();
        if width == 0 || height == 0 || samples.len() < width as usize * height as usize * channels
        {
            return None;
        }
        let fraction = |value: u16| f32::from(value) / 65535.0;
        let byte = |value: f32| (value * 255.0).round().clamp(0.0, 255.0) as u8;
        let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
        for (chunk_index, chunk) in samples
            .chunks(channels * CANCEL_PIXELS_PER_CHECK)
            .enumerate()
        {
            if chunk_index != 0 && render_cancelled() {
                return None;
            }
            for pixel in chunk.chunks_exact(channels) {
                // /Decode maps the codec's normalized sample; keeping it in f32
                // preserves the extra bits the byte path loses.
                let component =
                    |index: usize| decoded_fraction(image, index, u32::from(pixel[index]), 65535);
                let color = if image.lab {
                    // Lab samples read as L 0..100, a*/b* -128..127 (ISO 32000-1
                    // Table 89) at the full codestream precision.
                    let rgb = crate::icc::lab_to_srgb(
                        component(0) * 100.0,
                        component(1) * 255.0 - 128.0,
                        component(2) * 255.0 - 128.0,
                    );
                    [byte(rgb[0]), byte(rgb[1]), byte(rgb[2])]
                } else {
                    match (image.color_space, image.icc.as_deref()) {
                        (ImageColorSpace::Gray, None) => {
                            let value = byte(component(0));
                            [value, value, value]
                        }
                        (ImageColorSpace::Gray, Some(IccProfile::Gray(profile))) => {
                            profile.apply_f32_with_policy(component(0), intent, bpc)
                        }
                        (ImageColorSpace::Rgb, None) => {
                            [byte(component(0)), byte(component(1)), byte(component(2))]
                        }
                        (ImageColorSpace::Rgb, Some(IccProfile::Rgb(profile))) => match profile {
                            crate::RgbProfile::Lut(lut) => lut.apply_f32_with_policy(
                                &[component(0), component(1), component(2)],
                                intent,
                                bpc,
                            ),
                            // A matrix/TRC shaper has no float entry point; it
                            // quantises its input like lcms' 8-bit input stage.
                            crate::RgbProfile::Matrix(matrix) => matrix.apply_with_policy(
                                [byte(component(0)), byte(component(1)), byte(component(2))],
                                intent,
                                bpc,
                            ),
                        },
                        // A parametric CalRGB shaper already works on f32; keep
                        // the codestream's extra bits instead of rounding first
                        // (the byte-level hook below skips this path).
                        (ImageColorSpace::Rgb, Some(IccProfile::CalRgb(profile))) => {
                            let rgb = profile.apply([component(0), component(1), component(2)]);
                            [byte(rgb[0]), byte(rgb[1]), byte(rgb[2])]
                        }
                        (ImageColorSpace::Cmyk, Some(IccProfile::Cmyk(profile))) => profile
                            .apply_f32_with_policy(
                                &[
                                    fraction(pixel[0]),
                                    fraction(pixel[1]),
                                    fraction(pixel[2]),
                                    fraction(pixel[3]),
                                ],
                                intent,
                                bpc,
                            ),
                        _ => unreachable!(),
                    }
                };
                let alpha = if has_alpha {
                    // The same sample the 8-bit view would have produced.
                    (f32::from(pixel[components]) * 255.0 / 65535.0).round() as u8
                } else {
                    255
                };
                rgba.extend_from_slice(&[color[0], color[1], color[2], alpha]);
            }
        }
        return Some((width, height, rgba));
    }
    let samples = decoded.data_u8();
    if width == 0 || height == 0 || samples.len() < width as usize * height as usize * channels {
        return None;
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for (chunk_index, chunk) in samples
        .chunks(channels * CANCEL_PIXELS_PER_CHECK)
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return None;
        }
        for pixel in chunk.chunks_exact(channels) {
            let color = match components {
                1 => [pixel[0], pixel[0], pixel[0]],
                4 => cmyk_rgb(image, [pixel[0], pixel[1], pixel[2], pixel[3]], intent, bpc),
                _ => [pixel[0], pixel[1], pixel[2]],
            };
            let alpha = if has_alpha { pixel[components] } else { 255 };
            rgba.extend_from_slice(&[color[0], color[1], color[2], alpha]);
        }
    }
    Some((width, height, rgba))
}

/// Convert `/SMask /Matte` components (in the parent image's colour space)
/// to the RGB triple the unpremultiply formula works in.
pub(crate) fn matte_rgb(image: &ImageData, matte: &[f32], intent: u8, bpc: Bpc) -> [f32; 3] {
    let component = |index: usize| matte.get(index).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    match image.color_space {
        ImageColorSpace::Gray => {
            let gray = component(0) * 255.0;
            [gray, gray, gray]
        }
        ImageColorSpace::Rgb => [
            component(0) * 255.0,
            component(1) * 255.0,
            component(2) * 255.0,
        ],
        ImageColorSpace::Cmyk => {
            let rgb = cmyk_rgb(
                image,
                [
                    (component(0) * 255.0).round() as u8,
                    (component(1) * 255.0).round() as u8,
                    (component(2) * 255.0).round() as u8,
                    (component(3) * 255.0).round() as u8,
                ],
                intent,
                bpc,
            );
            [f32::from(rgb[0]), f32::from(rgb[1]), f32::from(rgb[2])]
        }
        ImageColorSpace::Indexed => {
            // The single component is the palette index (pdf.js
            // IndexedCS.getRgbItem, colorspace.js:495-508).
            let index = matte.first().copied().unwrap_or(0.0).round().max(0.0) as usize;
            let entry = indexed_rgb(image, index, intent, bpc);
            [
                f32::from(entry[0]),
                f32::from(entry[1]),
                f32::from(entry[2]),
            ]
        }
    }
}

/// `/Decode` bounds for one component; missing or short arrays fall back to
/// the PDF defaults (0..1 for colour, 0..max for an index).
pub(crate) fn decode_bounds(image: &ImageData, component: usize, maximum: u32) -> (f32, f32) {
    if image.color_space == ImageColorSpace::Indexed {
        if let Some(decode) = &image.decode {
            if decode.len() >= 2 {
                return (decode[0], decode[1]);
            }
        }
        return (0.0, maximum as f32);
    }
    image
        .decode
        .as_ref()
        .and_then(|decode| {
            (decode.len() >= component * 2 + 2)
                .then(|| (decode[component * 2], decode[component * 2 + 1]))
        })
        .unwrap_or((0.0, 1.0))
}

pub(crate) fn decoded_fraction(
    image: &ImageData,
    component: usize,
    sample: u32,
    maximum: u32,
) -> f32 {
    let (minimum, maximum_value) = decode_bounds(image, component, maximum);
    let raw = if maximum == 0 {
        0.0
    } else {
        sample as f32 / maximum as f32
    };
    (minimum + raw * (maximum_value - minimum)).clamp(0.0, 1.0)
}

pub(crate) fn decoded_index(
    image: &ImageData,
    sample: u32,
    maximum: u32,
    palette_len: usize,
) -> usize {
    let (minimum, maximum_value) = decode_bounds(image, 0, maximum);
    let raw = if maximum == 0 {
        0.0
    } else {
        sample as f32 / maximum as f32
    };
    let index = (minimum + raw * (maximum_value - minimum)).round();
    (index.max(0.0) as usize).min(palette_len.saturating_sub(1))
}

/// RGB for one `/Indexed` palette entry.  When the base space is an ICC
/// CMYK profile, converting the stored CMYK tint keeps the entry consistent
/// with an image whose palette was patched at paint time (and with the ink
/// passes, which link the same tints).
pub(crate) fn indexed_rgb(image: &ImageData, index: usize, intent: u8, bpc: Bpc) -> [u8; 3] {
    // An Indexed image whose RGB base is an /ICCBased profile keeps the source
    // components, so the entry converts under the paint-time intent/BPC
    // instead of the parse-time intent 0 / BPC off baked into `palette`.
    if let (Some(source), Some(profile)) =
        (image.palette_src.as_deref(), image.palette_icc.as_deref())
    {
        if let Some(entry) = source.get(index) {
            let components = [
                f32::from(entry[0]) / 255.0,
                f32::from(entry[1]) / 255.0,
                f32::from(entry[2]) / 255.0,
                f32::from(entry[3]) / 255.0,
            ];
            if let Some(rgb) = profile.convert_components(&components, intent, bpc) {
                return [
                    (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                ];
            }
        }
    }
    if let (Some(palette), Some(IccProfile::Cmyk(profile))) = (
        image.cmyk_palette.as_deref(),
        image.cmyk_palette_icc.as_deref(),
    ) {
        if let Some(tint) = palette.get(index) {
            return profile.apply_with_policy(*tint, intent, bpc);
        }
    }
    image
        .palette
        .as_deref()
        .and_then(|palette| palette.get(index))
        .copied()
        .unwrap_or([0, 0, 0])
}

pub(crate) fn decode_raw_image_rgba(
    image: &ImageData,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    let width = image.width as usize;
    let height = image.height as usize;
    let bits = image.bits_per_component as usize;
    if width == 0 || height == 0 || !(1..=16).contains(&bits) {
        return None;
    }
    let components = match image.color_space {
        ImageColorSpace::Gray | ImageColorSpace::Indexed => 1,
        ImageColorSpace::Rgb => 3,
        ImageColorSpace::Cmyk => 4,
    };
    let row_bytes = (width * components * bits).div_ceil(8);
    if image.data.len() < row_bytes * height {
        return None;
    }
    if bits == 8 {
        return decode_raw_image_rgba_8(image, width, height, components, intent, bpc);
    }
    let maximum = (1u32 << bits) - 1;
    // One conversion per palette entry per decode; the per-pixel reads below
    // then only index the table.
    let indexed_lut = (image.color_space == ImageColorSpace::Indexed).then(|| {
        let palette_len = image.palette.as_deref().map_or(1, Vec::len);
        (0..palette_len)
            .map(|index| indexed_rgb(image, index, intent, bpc))
            .collect::<Vec<[u8; 3]>>()
    });
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        if y & 15 == 0 && render_cancelled() {
            return None;
        }
        let row_start = y * row_bytes * 8;
        for x_start in (0..width).step_by(CANCEL_PIXELS_PER_CHECK) {
            if x_start != 0 && render_cancelled() {
                return None;
            }
            let x_end = (x_start + CANCEL_PIXELS_PER_CHECK).min(width);
            for x in x_start..x_end {
                let mut samples = [0u32; 4];
                for (component, sample) in samples.iter_mut().enumerate().take(components) {
                    let bit = row_start + (x * components + component) * bits;
                    let mut value = 0u32;
                    for offset in 0..bits {
                        let position = bit + offset;
                        let byte = image.data[position / 8];
                        value = (value << 1) | u32::from((byte >> (7 - position % 8)) & 1);
                    }
                    *sample = value;
                }
                let alpha_index = rgba.len() + 3;
                if image.image_mask {
                    // Stencil: sample 0 paints, sample 1 is transparent by
                    // default; /Decode [1 0] inverts that.  The tint is applied
                    // at draw time from the current fill colour.
                    let fraction = decoded_fraction(image, 0, samples[0], maximum);
                    let alpha = ((1.0 - fraction).clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba.extend_from_slice(&[255, 255, 255, alpha]);
                    continue;
                }
                match image.color_space {
                    ImageColorSpace::Indexed => {
                        let palette_len = image.palette.as_deref().map_or(1, Vec::len);
                        let index = decoded_index(image, samples[0], maximum, palette_len);
                        let entry = indexed_lut
                            .as_ref()
                            .and_then(|lut| lut.get(index))
                            .copied()
                            .unwrap_or([0, 0, 0]);
                        rgba.extend_from_slice(&[entry[0], entry[1], entry[2], 255]);
                    }
                    ImageColorSpace::Gray => {
                        let fraction = decoded_fraction(image, 0, samples[0], maximum);
                        if bits > 8 {
                            // Keep the extra precision until after the profile
                            // curve; quantising to 8 bits first is what the
                            // generic loop used to do before an ICC transform.
                            if let Some(IccProfile::Gray(profile)) = image.icc.as_deref() {
                                let rgb = profile.apply_f32_with_policy(fraction, intent, bpc);
                                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                                continue;
                            }
                        }
                        let gray = (fraction * 255.0).round().clamp(0.0, 255.0) as u8;
                        rgba.extend_from_slice(&[gray, gray, gray, 255]);
                    }
                    ImageColorSpace::Rgb => {
                        let red = (decoded_fraction(image, 0, samples[0], maximum) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        let green = (decoded_fraction(image, 1, samples[1], maximum) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        let blue = (decoded_fraction(image, 2, samples[2], maximum) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        rgba.extend_from_slice(&[red, green, blue, 255]);
                    }
                    ImageColorSpace::Cmyk => {
                        let components = [
                            decoded_fraction(image, 0, samples[0], maximum),
                            decoded_fraction(image, 1, samples[1], maximum),
                            decoded_fraction(image, 2, samples[2], maximum),
                            decoded_fraction(image, 3, samples[3], maximum),
                        ];
                        // A 16-bit sample carries eight extra bits per channel;
                        // feeding those to the profile grid (or through its f32
                        // path) avoids the banding the 8-bit quantisation
                        // introduces before the ICC transform.
                        let rgba_values =
                            components.map(|value| (value * 255.0).round().clamp(0.0, 255.0) as u8);
                        let rgb = match image.icc.as_deref() {
                            Some(IccProfile::Cmyk(profile)) if bits > 8 => {
                                profile.apply_f32_with_policy(&components, intent, bpc)
                            }
                            Some(IccProfile::Cmyk(profile)) => {
                                profile.apply_with_policy(rgba_values, intent, bpc)
                            }
                            _ => crate::cmyk::to_rgb(
                                rgba_values[0],
                                rgba_values[1],
                                rgba_values[2],
                                rgba_values[3],
                            ),
                        };
                        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                }
                // /Mask compares raw samples (the index for Indexed), clamped to
                // the bit depth, and is ignored when the image has its own
                // /SMask (pdfium cpdf_dib.cpp:1244-1252; pdf.js image.js:697-716).
                if let Some(ranges) = &image.mask_ranges {
                    if image.smask.is_none() {
                        let values: Vec<i64> = match image.color_space {
                            ImageColorSpace::Indexed => vec![i64::from(samples[0])],
                            ImageColorSpace::Gray => vec![i64::from(samples[0])],
                            ImageColorSpace::Rgb => {
                                samples[..3].iter().map(|value| i64::from(*value)).collect()
                            }
                            ImageColorSpace::Cmyk => {
                                samples[..4].iter().map(|value| i64::from(*value)).collect()
                            }
                        };
                        let maximum = i64::from(maximum);
                        let masked = values.len() * 2 <= ranges.len()
                            && values.iter().enumerate().all(|(index, value)| {
                                let low = ranges[index * 2].clamp(0, maximum);
                                let high = ranges[index * 2 + 1].clamp(0, maximum);
                                low <= *value && *value <= high
                            });
                        if masked {
                            rgba[alpha_index] = 0;
                        }
                    }
                }
            }
        }
    }
    Some((width as u32, height as u32, rgba))
}

/// 8-bit raw images are the common case (Flate RGB/gray slides, PNG-style
/// samples).  The generic decoder extracts every sample bit-by-bit and
/// re-evaluates `/Decode` per pixel; this path reads bytes directly and
/// precomputes the 256-entry sample and alpha maps.
pub(crate) fn decode_raw_image_rgba_8(
    image: &ImageData,
    width: usize,
    height: usize,
    components: usize,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
    if render_cancelled() {
        return None;
    }
    let row_bytes = width * components;
    if image.data.len() < row_bytes * height {
        return None;
    }
    if image.decode.is_none()
        && !image.image_mask
        && image.mask_ranges.is_none()
        && image.smask.is_none()
    {
        let samples = &image.data[..row_bytes * height];
        let mut rgba = vec![0u8; width * height * 4];
        let pixels = rgba.as_chunks_mut::<4>().0;
        match image.color_space {
            ImageColorSpace::Rgb => {
                for (chunk_index, (out, src)) in pixels
                    .chunks_mut(CANCEL_PIXELS_PER_CHECK)
                    .zip(samples.chunks(CANCEL_PIXELS_PER_CHECK * 3))
                    .enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return None;
                    }
                    for (pixel, sample) in out.iter_mut().zip(src.chunks_exact(3)) {
                        *pixel = [sample[0], sample[1], sample[2], 255];
                    }
                }
            }
            ImageColorSpace::Gray => {
                for (chunk_index, (out, src)) in pixels
                    .chunks_mut(CANCEL_PIXELS_PER_CHECK)
                    .zip(samples.chunks(CANCEL_PIXELS_PER_CHECK))
                    .enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return None;
                    }
                    for (pixel, &value) in out.iter_mut().zip(src.iter()) {
                        *pixel = [value, value, value, 255];
                    }
                }
            }
            ImageColorSpace::Cmyk => {
                for (chunk_index, (out, src)) in pixels
                    .chunks_mut(CANCEL_PIXELS_PER_CHECK)
                    .zip(samples.chunks(CANCEL_PIXELS_PER_CHECK * 4))
                    .enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return None;
                    }
                    for (pixel, sample) in out.iter_mut().zip(src.chunks_exact(4)) {
                        let rgb = cmyk_rgb(
                            image,
                            [sample[0], sample[1], sample[2], sample[3]],
                            intent,
                            bpc,
                        );
                        *pixel = [rgb[0], rgb[1], rgb[2], 255];
                    }
                }
            }
            ImageColorSpace::Indexed => {
                let palette_len = image.palette.as_deref().map_or(1, Vec::len);
                if width * height > 256 && palette_len > 0 && palette_len <= 256 {
                    let mut lut = [[0u8; 3]; 256];
                    for (index, entry) in lut.iter_mut().enumerate() {
                        *entry = indexed_rgb(image, index, intent, bpc);
                    }
                    for (chunk_index, (out, src)) in pixels
                        .chunks_mut(CANCEL_PIXELS_PER_CHECK)
                        .zip(samples.chunks(CANCEL_PIXELS_PER_CHECK))
                        .enumerate()
                    {
                        if chunk_index != 0 && render_cancelled() {
                            return None;
                        }
                        for (pixel, &sample) in out.iter_mut().zip(src.iter()) {
                            let entry = lut[usize::from(sample)];
                            *pixel = [entry[0], entry[1], entry[2], 255];
                        }
                    }
                } else {
                    for (chunk_index, (out, src)) in pixels
                        .chunks_mut(CANCEL_PIXELS_PER_CHECK)
                        .zip(samples.chunks(CANCEL_PIXELS_PER_CHECK))
                        .enumerate()
                    {
                        if chunk_index != 0 && render_cancelled() {
                            return None;
                        }
                        for (pixel, &sample) in out.iter_mut().zip(src.iter()) {
                            let entry = indexed_rgb(image, usize::from(sample), intent, bpc);
                            *pixel = [entry[0], entry[1], entry[2], 255];
                        }
                    }
                }
            }
        }
        return Some((width as u32, height as u32, rgba));
    }
    let has_decode = image.decode.is_some();
    let mut decoded = [[0u8; 256]; 4];
    if has_decode {
        for (component, lut) in decoded.iter_mut().enumerate().take(components) {
            for (sample, slot) in lut.iter_mut().enumerate() {
                *slot = (decoded_fraction(image, component, sample as u32, 255) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
    let stencil_alpha = if image.image_mask {
        let mut lut = [0u8; 256];
        for (sample, slot) in lut.iter_mut().enumerate() {
            let fraction = decoded_fraction(image, 0, sample as u32, 255);
            *slot = ((1.0 - fraction).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        Some(lut)
    } else {
        None
    };
    let palette = if image.color_space == ImageColorSpace::Indexed {
        let palette_len = image.palette.as_deref().map_or(1, Vec::len);
        let mut lut = [[0u8; 3]; 256];
        for (sample, slot) in lut.iter_mut().enumerate() {
            let index = decoded_index(image, sample as u32, 255, palette_len);
            *slot = indexed_rgb(image, index, intent, bpc);
        }
        Some(lut)
    } else {
        None
    };
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        if y & 15 == 0 && render_cancelled() {
            return None;
        }
        let row_start = y * row_bytes;
        let row = &image.data[row_start..row_start + row_bytes];
        for x_start in (0..width).step_by(CANCEL_PIXELS_PER_CHECK) {
            if x_start != 0 && render_cancelled() {
                return None;
            }
            let x_end = (x_start + CANCEL_PIXELS_PER_CHECK).min(width);
            for x in x_start..x_end {
                let start = x * components;
                let sample = &row[start..start + components];
                if let Some(alpha) = &stencil_alpha {
                    rgba.extend_from_slice(&[255, 255, 255, alpha[usize::from(sample[0])]]);
                    continue;
                }
                match image.color_space {
                    ImageColorSpace::Indexed => {
                        let entry = palette
                            .as_ref()
                            .and_then(|palette| palette.get(usize::from(sample[0])))
                            .copied()
                            .unwrap_or([0, 0, 0]);
                        rgba.extend_from_slice(&[entry[0], entry[1], entry[2], 255]);
                    }
                    ImageColorSpace::Gray => {
                        let value = if has_decode {
                            decoded[0][usize::from(sample[0])]
                        } else {
                            sample[0]
                        };
                        rgba.extend_from_slice(&[value, value, value, 255]);
                    }
                    ImageColorSpace::Rgb => {
                        let value = |component: usize| {
                            if has_decode {
                                decoded[component][usize::from(sample[component])]
                            } else {
                                sample[component]
                            }
                        };
                        rgba.extend_from_slice(&[value(0), value(1), value(2), 255]);
                    }
                    ImageColorSpace::Cmyk => {
                        let value = |component: usize| {
                            if has_decode {
                                decoded[component][usize::from(sample[component])]
                            } else {
                                sample[component]
                            }
                        };
                        let rgb =
                            cmyk_rgb(image, [value(0), value(1), value(2), value(3)], intent, bpc);
                        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                }
                if let Some(ranges) = &image.mask_ranges {
                    if image.smask.is_none() {
                        let components = match image.color_space {
                            ImageColorSpace::Indexed | ImageColorSpace::Gray => 1,
                            ImageColorSpace::Rgb => 3,
                            ImageColorSpace::Cmyk => 4,
                        };
                        let masked = components * 2 <= ranges.len()
                            && (0..components).all(|component| {
                                let value = i64::from(sample[component]);
                                let low = ranges[component * 2].clamp(0, 255);
                                let high = ranges[component * 2 + 1].clamp(0, 255);
                                low <= value && value <= high
                            });
                        if masked {
                            let alpha = rgba.len() - 1;
                            rgba[alpha] = 0;
                        }
                    }
                }
            }
        }
    }
    Some((width as u32, height as u32, rgba))
}

/// Whether an op subtree contains an image carrying its own `/SMask`, which
/// suppresses the graphics-state soft mask for that object (pdfium
/// `cpdf_renderstatus.cpp:681-688`).  Transparency groups are not descended
/// into: the mask applies to the group as one object, so an image inside a
/// form cannot suppress it.
pub(crate) fn contains_exempt_image(ops: &[DrawOp]) -> bool {
    ops.iter().enumerate().any(|(index, op)| {
        if index & 1023 == 0 && render_cancelled() {
            return false;
        }
        match op {
            DrawOp::Image { image, .. } => image.smask.is_some(),
            DrawOp::Clip { ops, .. } => contains_exempt_image(ops),
            _ => false,
        }
    })
}
