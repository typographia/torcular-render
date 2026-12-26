//! Display-list walking: glyph runs, clipping, culling and per-op drawing.

use super::*;

/// Draws a list of operations, grouping consecutive bitmap-glyph paths of one
/// text run so their origins can be snapped with pdfium's accumulated-advance
/// correction.
pub(crate) fn draw_ops(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    ops: &[DrawOp],
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
) -> Result<(), RenderError> {
    draw_ops_culled(canvas, ops, transform, viewport, mask, None, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_ops_sub_canvas(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    ops: &[DrawOp],
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
    clip: Option<DeviceClip>,
) -> Result<(), RenderError> {
    draw_ops_culled(canvas, ops, transform, viewport, mask, clip, false)
}

/// Fills, stroke outlines and clip coverage use the analytic rasteriser in the
/// tiny-skia fork.  The 829-page A/B for fills alone (same binary) had 165
/// pages better and 66 worse, the worst by 2.5e-5; strokes and clip masks were
/// switched on after their own A/B.  TORCULAR_SUPERSAMPLE_AA=1 restores the old
/// 4x4 path for a performance/quality comparison.
pub(crate) fn exact_aa_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("TORCULAR_SUPERSAMPLE_AA").is_none())
}

pub(crate) fn fill_path_with_aa(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    path: &tiny_skia::Path,
    paint: &tiny_skia::Paint<'_>,
    rule: FillRule,
    transform: Transform,
    mask: Option<&Mask>,
) {
    if exact_aa_enabled() {
        canvas.fill_path_exact_aa(path, paint, rule, transform, mask);
    } else {
        canvas.fill_path(path, paint, rule, transform, mask);
    }
}

/// Strokes with the same AA switch as [`fill_path_with_aa`].  Hairline
/// stroking, dashing and the stroke outline are identical in both modes; only
/// the outline fill's coverage rasteriser changes.
pub(crate) fn stroke_path_with_aa(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    path: &tiny_skia::Path,
    paint: &tiny_skia::Paint<'_>,
    stroke: &Stroke,
    transform: Transform,
    mask: Option<&Mask>,
) {
    if exact_aa_enabled() {
        canvas.stroke_path_exact_aa(path, paint, stroke, transform, mask);
    } else {
        canvas.stroke_path(path, paint, stroke, transform, mask);
    }
}

/// Builds clip coverage with the same AA switch as fills.
pub(crate) fn mask_fill_path_with_aa(
    mask: &mut Mask,
    path: &tiny_skia::Path,
    rule: FillRule,
    anti_alias: bool,
    transform: Transform,
) {
    if exact_aa_enabled() {
        mask.fill_path_exact_aa(path, rule, anti_alias, transform);
    } else {
        mask.fill_path(path, rule, anti_alias, transform);
    }
}

/// Combines a CMYK group's two ink passes into colour.
///
/// A pass paints the complement of its inks as colour, so a premultiplied
/// channel un-premultiplied and complemented is the tint that pass carries.
/// The four tints are converted through the group's `/ICCBased` profile when
/// it has one (otherwise with the device table), then premultiplied again by
/// the coverage, which both passes agree on because they paint the same
/// shapes at the same alphas.
pub(crate) fn combine_cmyk(
    cmy: &Pixmap,
    k: &Pixmap,
    icc: Option<&IccProfile>,
    intent: u8,
    bpc: Bpc,
    out: &mut Pixmap,
) -> bool {
    const PIXELS_PER_CHECK: usize = 4096;
    let cmy_pixels = cmy.data().as_chunks::<4>().0;
    let k_pixels = k.data().as_chunks::<4>().0;
    for (chunk_index, ((out_chunk, cmy_chunk), k_chunk)) in out
        .data_mut()
        .as_chunks_mut::<4>()
        .0
        .chunks_mut(PIXELS_PER_CHECK)
        .zip(cmy_pixels.chunks(PIXELS_PER_CHECK))
        .zip(k_pixels.chunks(PIXELS_PER_CHECK))
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return false;
        }
        for ((pixel, cmy_pixel), k_pixel) in out_chunk.iter_mut().zip(cmy_chunk).zip(k_chunk) {
            let alpha = cmy_pixel[3];
            if alpha == 0 {
                *pixel = [0, 0, 0, 0];
                continue;
            }
            // The tint the pass painted: un-premultiply, then complement back.
            let tint = |value: u8| {
                let straight = (u32::from(value) * 255 + u32::from(alpha) / 2) / u32::from(alpha);
                255 - straight.min(255) as u8
            };
            let cmyk = [
                tint(cmy_pixel[0]),
                tint(cmy_pixel[1]),
                tint(cmy_pixel[2]),
                tint(k_pixel[0]),
            ];
            let rgb = match icc {
                Some(IccProfile::Cmyk(profile)) => profile.apply_with_policy(cmyk, intent, bpc),
                _ => crate::cmyk::to_rgb(cmyk[0], cmyk[1], cmyk[2], cmyk[3]),
            };
            let premultiply = |value: u8| ((u32::from(value) * u32::from(alpha) + 127) / 255) as u8;
            *pixel = [
                premultiply(rgb[0]),
                premultiply(rgb[1]),
                premultiply(rgb[2]),
                alpha,
            ];
        }
    }
    true
}

/// Converts a premultiplied buffer to grey in place, keeping its alpha.
///
/// A transparency group whose /CS is a one-component space blends in
/// DeviceGray (ISO 32000-1 11.4.7), so its contents reach the page without
/// colour.  The weights are Rec.709 luma, the ones the CSS grayscale filter
/// uses, which is what pdf.js applies to a finished group canvas
/// (canvas.js:3816-3845).  Luma is linear in the premultiplied channels, so
/// no un-premultiplication is needed.
pub(crate) fn gray_premultiplied(pixmap: &mut Pixmap) -> bool {
    const PIXELS_PER_CHECK: usize = 4096;
    for (chunk_index, chunk) in pixmap
        .data_mut()
        .as_chunks_mut::<4>()
        .0
        .chunks_mut(PIXELS_PER_CHECK)
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return false;
        }
        for pixel in chunk {
            let gray = (0.2126 * f32::from(pixel[0])
                + 0.7152 * f32::from(pixel[1])
                + 0.0722 * f32::from(pixel[2])
                + 0.5) as u8;
            pixel[0] = gray;
            pixel[1] = gray;
            pixel[2] = gray;
        }
    }
    true
}

/// Device position of one tile of a tiling pattern.
///
/// Every cell is placed at its own pattern-space origin `(col * XStep,
/// row * YStep)`, transformed to the device and rounded to the pixel 鈥?the
/// rule pdfium's EmbedPDF branch landed in cpdf_rendertiling.cpp:187-235
/// ("every cell is placed at its own position, rounded to the pixel").
///
/// pdfium's 8125 release and the corpus goldens instead step each aligned
/// cell by the cell's width rounded up, so a 7.68 px step lands at
/// 0, 8, 16, 24 while the spec's multiples of /XStep land at 0, 8, 15, 23.
/// That rule drifts a fraction of a pixel further from the pattern origin
/// with every cell, which upstream itself fixed as a bug; ISO 32000-1
/// 8.7.3.1 asks for replication at multiples of XStep/YStep, so the exact
/// position is what we keep (docs/notes/raster-parity.md).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_origin(
    pattern_to_device: Transform,
    left_offset: f32,
    top_offset: f32,
    col: i64,
    row: i64,
    x_step: f32,
    y_step: f32,
) -> (i32, i32) {
    let mut point = tiny_skia::Point::from_xy(col as f32 * x_step, row as f32 * y_step);
    pattern_to_device.map_point(&mut point);
    (
        (point.x + left_offset).round() as i32,
        (point.y + top_offset).round() as i32,
    )
}

fn op_glyph(op: &DrawOp) -> Option<&crate::GlyphSnap> {
    match op {
        DrawOp::Path {
            glyph: Some(glyph), ..
        } => Some(glyph.as_ref()),
        DrawOp::GlyphPath { glyph, .. } => Some(glyph),
        _ => None,
    }
}

pub(crate) fn draw_ops_culled(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    ops: &[DrawOp],
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
    clip: Option<DeviceClip>,
    // True for the page's own canvas: pdfium's shading device chain ends in
    // TWO copies of the device transform there (mtObj2Device and the
    // CPDF_DeviceBuffer matrix, cpdf_rendershading.cpp:1062), and only the
    // page render mirrors that.  Sub-canvases (tiling cells, groups, masks)
    // empirically match pdfium with the single transform.
    root: bool,
) -> Result<(), RenderError> {
    let mut index = 0;
    while index < ops.len() {
        // One relaxed load per display-list operation is negligible next to
        // the draw itself and bounds a runaway render (a huge image, a
        // pathological path) to one operation of latency.
        if render_cancelled() {
            return Err(RenderError::cancelled());
        }
        let run = op_glyph(&ops[index]).map(|glyph| glyph.run);
        if let Some(run) = run {
            let mut end = index + 1;
            while end < ops.len() {
                if op_glyph(&ops[end]).is_some_and(|glyph| glyph.run == run) {
                    end += 1;
                } else {
                    break;
                }
            }
            let visible = match clip {
                Some(clip) => {
                    let mut bounds: Option<(f32, f32, f32, f32)> = None;
                    for op in &ops[index..end] {
                        if let Some(b) = device_bounds(op.bbox(), transform) {
                            bounds = Some(match bounds {
                                Some((x, y, w, h)) => (
                                    x.min(b.0),
                                    y.min(b.1),
                                    (x + w).max(b.0 + b.2) - x.min(b.0),
                                    (y + h).max(b.1 + b.3) - y.min(b.1),
                                ),
                                None => b,
                            });
                        } else {
                            bounds = None;
                            break;
                        }
                    }
                    bounds.is_none_or(|bounds| clip.intersects(bounds, 8.0))
                }
                None => true,
            };
            if visible {
                draw_glyph_run(
                    canvas,
                    &ops[index..end],
                    transform,
                    viewport,
                    mask,
                    clip,
                    root,
                )?;
            }
            index = end;
        } else {
            let visible = match clip {
                Some(clip) => device_bounds(ops[index].bbox(), transform).is_none_or(|bounds| {
                    clip.intersects(bounds, cull_margin(&ops[index], transform))
                }),
                None => true,
            };
            if visible {
                draw_op(canvas, &ops[index], transform, viewport, mask, clip, root)?;
            }
            index += 1;
        }
    }
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    Ok(())
}

thread_local! {
    static GLYPH_RUN_SCRATCH: RefCell<Vec<Vec<crate::GlyphSnap>>> =
        const { RefCell::new(Vec::new()) };
    static GLYPH_SHIFT_SCRATCH: RefCell<Vec<Vec<(f32, f32)>>> =
        const { RefCell::new(Vec::new()) };
    static GLYPH_SNAP_SCRATCH: RefCell<Vec<Vec<(i32, i32)>>> =
        const { RefCell::new(Vec::new()) };
}

const SCRATCH_VEC_ENTRIES: usize = 8;
const SCRATCH_VEC_BYTES: usize = 64 * 1024;

struct ScratchVec<T: 'static> {
    data: Option<Vec<T>>,
    pool: &'static std::thread::LocalKey<RefCell<Vec<Vec<T>>>>,
}

fn take_scratch_vec<T: 'static>(
    pool: &'static std::thread::LocalKey<RefCell<Vec<Vec<T>>>>,
    minimum: usize,
) -> ScratchVec<T> {
    let mut data = pool
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    data.clear();
    if data.capacity() < minimum {
        data.reserve(minimum - data.capacity());
    }
    ScratchVec {
        data: Some(data),
        pool,
    }
}

impl<T: 'static> ScratchVec<T> {
    fn resize(&mut self, len: usize, value: T)
    where
        T: Clone,
    {
        self.data
            .as_mut()
            .expect("scratch vector is live")
            .resize(len, value);
    }

    fn push(&mut self, value: T) {
        self.data
            .as_mut()
            .expect("scratch vector is live")
            .push(value);
    }

    fn as_slice(&self) -> &[T] {
        self.data.as_ref().expect("scratch vector is live")
    }
}

impl<T: 'static> std::ops::Deref for ScratchVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: 'static> std::ops::DerefMut for ScratchVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.data
            .as_mut()
            .expect("scratch vector is live")
            .as_mut_slice()
    }
}

impl<T: 'static> Drop for ScratchVec<T> {
    fn drop(&mut self) {
        let Some(data) = self.data.take() else {
            return;
        };
        if data.capacity().saturating_mul(std::mem::size_of::<T>()) > SCRATCH_VEC_BYTES {
            return;
        }
        self.pool.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < SCRATCH_VEC_ENTRIES {
                pool.push(data);
            }
        });
    }
}

/// Device-pixel shifts for one run, following pdfium `AdjustGlyphSpace`
/// (cfx_renderdevice.cpp:52-92): every origin is rounded to the device grid,
/// then walking the run right-to-left, a glyph moves one pixel towards its
/// successor when the true spacing exceeds the snapped spacing by more than
/// half a pixel.  Runs that are not axis-aligned in device space are snapped
/// but not corrected.
fn fill_glyph_run_shifts(
    glyphs: &[crate::GlyphSnap],
    transform: Transform,
    viewport: &Viewport,
    shifts: &mut [(f32, f32)],
) {
    if glyphs.is_empty() {
        return;
    }
    // Text taller than 50 device units takes pdfium's outline path, which
    // does not snap the bitmap-glyph origin.
    if glyphs[0].size * viewport.scale > 50.0 {
        return;
    }
    let mut snapped = take_scratch_vec(&GLYPH_SNAP_SCRATCH, glyphs.len());
    for (shift, glyph) in shifts.iter_mut().zip(glyphs.iter()) {
        let mut point = tiny_skia::Point::from_xy(
            glyph.origin.x as f32 / 1_000_000.0,
            glyph.origin.y as f32 / 1_000_000.0,
        );
        transform.map_point(&mut point);
        *shift = (point.x, point.y);
        snapped.push((point.x.round() as i32, point.y.round() as i32));
    }
    let vertical = snapped.last().map(|last| last.0) == snapped.first().map(|first| first.0);
    let same_row = snapped.last().map(|last| last.1) == snapped.first().map(|first| first.1);
    if vertical || same_row {
        for i in (2..glyphs.len()).rev() {
            let next = snapped[i];
            let current = snapped[i - 1];
            let (next_int, current_int) = if vertical {
                (next.1, current.1)
            } else {
                (next.0, current.0)
            };
            let (next_f, current_f) = if vertical {
                (shifts[i].1, shifts[i - 1].1)
            } else {
                (shifts[i].0, shifts[i - 1].0)
            };
            let space = next_int - current_int;
            let error = (next_f - current_f).abs() - (space as f32).abs();
            if error > 0.5 {
                let adjust = if space > 0 { -1 } else { 1 };
                if vertical {
                    snapped[i - 1].1 += adjust;
                } else {
                    snapped[i - 1].0 += adjust;
                }
            }
        }
    }
    for (shift, snapped) in shifts.iter_mut().zip(snapped.iter()) {
        // Relative to the unsnapped device origin, so the rasteriser moves
        // the path onto the snapped pixel and applies the correction.
        let (device_x, device_y) = *shift;
        *shift = (snapped.0 as f32 - device_x, snapped.1 as f32 - device_y);
    }
}

#[cfg(test)]
pub(crate) fn glyph_run_shifts(
    glyphs: &[crate::GlyphSnap],
    transform: Transform,
    viewport: &Viewport,
) -> Vec<(f32, f32)> {
    let mut shifts = vec![(0.0, 0.0); glyphs.len()];
    fill_glyph_run_shifts(glyphs, transform, viewport, &mut shifts);
    shifts
}

/// The em -> FreeType matrix for a glyph bitmap.
///
/// FreeType renders a y-up outline into a y-down bitmap, so the y row is
/// negated.  The off-diagonal terms are transposed, because FT_Matrix applies
/// `x' = xx*x + xy*y`, `y' = yx*x + yy*y` while tiny-skia's Transform is
/// `(sx, ky, kx, sy)` for `x' = sx*x + kx*y`, `y' = ky*x + sy*y`, and
/// `glyph_bitmap_mm` takes the array as `[xx, xy, yx, yy]`.
///
/// A /Rotate 90 or 270 page is displayed through a *transposed* page->device
/// matrix (pdfium's display matrix has a negative determinant for those), so
/// the same transposition maps the glyph the wrong way round and the text
/// comes out mirrored.  pdfium never folds the page rotation into the glyph
/// matrix: it rasterises the glyph in the page's own frame and lets the
/// rotated device place it.  Undo the page's transpose here, which is exactly
/// what swapping the two off-diagonal terms does; /Rotate 0 and 180 are
/// unaffected because their display matrix is diagonal.
pub(crate) fn glyph_bitmap_matrix(device: Transform, rotated_page: bool) -> [f64; 4] {
    let (xy_term, yx_term) = if rotated_page {
        (-(device.kx as f64), device.ky as f64)
    } else {
        (device.ky as f64, -(device.kx as f64))
    };
    [device.sx as f64, xy_term, yx_term, -(device.sy as f64)]
}

/// One cached fill-only glyph outline in the packed mask arena.  After
/// `glyph_run_shifts` every bitmap-path glyph origin lands on an integer device
/// pixel, so its coverage raster relative to that origin is identical wherever
/// it appears at the same scale and rotation.  All masks live back-to-back in
/// `GlyphCaches::data` (one allocation per cache clear instead of one Vec per
/// glyph); `left`/`top` are the integer offset from the snapped origin.
#[derive(Clone, Copy)]
struct GlyphMaskEntry {
    offset: usize,
    width: u32,
    height: u32,
    left: i32,
    top: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphMaskKey {
    shape: u64,
    sx: u32,
    ky: u32,
    kx: u32,
    sy: u32,
}

struct GlyphCaches {
    masks: HashMap<GlyphMaskKey, GlyphMaskEntry, FastBuildHasher>,
    data: Vec<u8>,
    bytes: usize,
}

impl GlyphCaches {
    fn clear(&mut self) {
        self.masks.clear();
        self.data.clear();
        self.bytes = 0;
    }

    fn reserve(&mut self, bytes: usize) {
        if self.bytes.saturating_add(bytes) > GLYPH_CACHE_BYTES {
            self.clear();
        }
    }
}

thread_local! {
    static GLYPH_CACHE: RefCell<GlyphCaches> = RefCell::new(GlyphCaches {
        masks: HashMap::default(),
        data: Vec::new(),
        bytes: 0,
    });
}

const GLYPH_CACHE_BYTES: usize = 8 * 1024 * 1024;

#[allow(clippy::too_many_arguments)]
type GlyphSourceTable = [[u8; 4]; 256];

thread_local! {
    /// Reusable FreeType glyph bitmap bytes for the LCD text path.
    static GLYPH_BITMAP_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// Precomputed source bytes by 8-bit coverage for a fill colour.  Text
    /// runs reuse a handful of colours, so this avoids repeating the four
    /// f32 source computations for every glyph pixel.
    static GLYPH_SOURCE_TABLES: RefCell<Vec<([u32; 4], std::rc::Rc<GlyphSourceTable>)>> =
        const { RefCell::new(Vec::new()) };
}

fn glyph_source_table(fill: [f32; 4]) -> std::rc::Rc<GlyphSourceTable> {
    let key = [
        fill[0].to_bits(),
        fill[1].to_bits(),
        fill[2].to_bits(),
        fill[3].to_bits(),
    ];
    GLYPH_SOURCE_TABLES.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((_, table)) = cache.iter().find(|(candidate, _)| *candidate == key) {
            return std::rc::Rc::clone(table);
        }
        if cache.len() >= 64 {
            cache.clear();
        }
        let red = fill[0].clamp(0.0, 1.0);
        let green = fill[1].clamp(0.0, 1.0);
        let blue = fill[2].clamp(0.0, 1.0);
        let alpha = fill[3].clamp(0.0, 1.0);
        let premul_red = red * alpha * 255.0;
        let premul_green = green * alpha * 255.0;
        let premul_blue = blue * alpha * 255.0;
        let alpha_255 = alpha * 255.0;
        let mut table = [[0u8; 4]; 256];
        for (coverage, slot) in table.iter_mut().enumerate() {
            let coverage = coverage as f32;
            *slot = [
                (premul_red * coverage * (1.0 / 255.0) + 0.5) as u8,
                (premul_green * coverage * (1.0 / 255.0) + 0.5) as u8,
                (premul_blue * coverage * (1.0 / 255.0) + 0.5) as u8,
                (alpha_255 * coverage * (1.0 / 255.0) + 0.5) as u8,
            ];
        }
        let table = std::rc::Rc::new(table);
        cache.push((key, std::rc::Rc::clone(&table)));
        table
    })
}

pub(crate) fn blit_glyph_mask(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    mask_data: &[u8],
    mask_width: u32,
    mask_height: u32,
    left: i32,
    top: i32,
    snapped_x: i32,
    snapped_y: i32,
    fill: [f32; 4],
    outer: Option<&Mask>,
) {
    let canvas_width = canvas.width() as i32;
    let canvas_height = canvas.height() as i32;
    let origin_x = snapped_x + left;
    let origin_y = snapped_y + top;
    let mask_width = mask_width as i32;
    let mask_height = mask_height as i32;
    let start_x = origin_x.max(0);
    let start_y = origin_y.max(0);
    let end_x = (origin_x + mask_width).min(canvas_width);
    let end_y = (origin_y + mask_height).min(canvas_height);
    if start_x >= end_x || start_y >= end_y {
        return;
    }
    let red = fill[0].clamp(0.0, 1.0);
    let green = fill[1].clamp(0.0, 1.0);
    let blue = fill[2].clamp(0.0, 1.0);
    let alpha = fill[3].clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return;
    }
    let outer_data = outer.map(Mask::data);
    if let Some(outer) = outer {
        if outer.width() as i32 != canvas_width || outer.height() as i32 != canvas_height {
            return;
        }
    }
    let stride = canvas_width as usize;
    let pixels = canvas.pixels_mut();
    let source_table = glyph_source_table([red, green, blue, alpha]);
    let width = (end_x - start_x) as usize;
    for y in start_y..end_y {
        if (y - start_y) & 15 == 0 && render_cancelled() {
            return;
        }
        let mask_start =
            (y - origin_y) as usize * mask_width as usize + (start_x - origin_x) as usize;
        let mask_slice = &mask_data[mask_start..mask_start + width];
        let row_start = y as usize * stride + start_x as usize;
        let row_pixels = &mut pixels[row_start..row_start + width];
        if let Some(outer_data) = outer_data {
            let outer_slice = &outer_data[row_start..row_start + width];
            for ((&coverage, pixel), &outer_coverage) in mask_slice
                .iter()
                .zip(row_pixels.iter_mut())
                .zip(outer_slice.iter())
            {
                if coverage == 0 || outer_coverage == 0 {
                    continue;
                }
                blend_glyph_source(pixel, source_table[coverage as usize], outer_coverage);
            }
        } else {
            for (&coverage, pixel) in mask_slice.iter().zip(row_pixels.iter_mut()) {
                if coverage == 0 {
                    continue;
                }
                blend_glyph_source(pixel, source_table[coverage as usize], 255);
            }
        }
    }
}

#[inline(always)]
fn blend_glyph_source(pixel: &mut PremultipliedColorU8, source: [u8; 4], outer_coverage: u8) {
    let source_red = source[0];
    let source_green = source[1];
    let source_blue = source[2];
    let source_alpha = source[3];
    if source_alpha == 255 && outer_coverage == 255 {
        *pixel = PremultipliedColorU8::from_rgba(source_red, source_green, source_blue, 255)
            .unwrap_or(PremultipliedColorU8::TRANSPARENT);
        return;
    }
    let outer_factor = f32::from(outer_coverage) * (1.0 / 255.0);
    let source_alpha = f32::from(source_alpha) * (1.0 / 255.0) * outer_factor;
    let inverse = 1.0 - source_alpha;
    let over_r = f32::from(source_red) * (1.0 / 255.0) * outer_factor
        + f32::from(pixel.red()) * (1.0 / 255.0) * inverse;
    let over_g = f32::from(source_green) * (1.0 / 255.0) * outer_factor
        + f32::from(pixel.green()) * (1.0 / 255.0) * inverse;
    let over_b = f32::from(source_blue) * (1.0 / 255.0) * outer_factor
        + f32::from(pixel.blue()) * (1.0 / 255.0) * inverse;
    let over_a = source_alpha + f32::from(pixel.alpha()) * (1.0 / 255.0) * inverse;
    *pixel = PremultipliedColorU8::from_rgba(
        (over_r * 255.0 + 0.5) as u8,
        (over_g * 255.0 + 0.5) as u8,
        (over_b * 255.0 + 0.5) as u8,
        (over_a * 255.0 + 0.5) as u8,
    )
    .unwrap_or(PremultipliedColorU8::TRANSPARENT);
}

enum GlyphPathSource<'a> {
    Segments(&'a [PathSegment]),
    Outline(&'a crate::GlyphOutline),
}

/// Draws a single fill-only glyph through the raster cache.  Returns false
/// when the op is not cacheable (stroke, non-Normal blend, huge text, no
/// shape id, degenerate path), leaving the caller to use the direct path.
#[allow(clippy::too_many_arguments)]
fn draw_glyph_cached(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    op: &DrawOp,
    glyph: crate::GlyphSnap,
    snapped_x: i32,
    snapped_y: i32,
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
) -> Result<bool, RenderError> {
    let (fill, source) = match op {
        DrawOp::Path {
            segments,
            fill: Some(fill),
            stroke: None,
            blend,
            ..
        } => {
            if *blend != crate::BlendMode::Normal {
                return Ok(false);
            }
            (*fill, GlyphPathSource::Segments(segments))
        }
        DrawOp::GlyphPath {
            outline,
            fill: Some(fill),
            blend,
            ..
        } => {
            if *blend != crate::BlendMode::Normal {
                return Ok(false);
            }
            (*fill, GlyphPathSource::Outline(outline))
        }
        _ => return Ok(false),
    };
    if glyph.shape == 0 || glyph.size * viewport.scale > 50.0 {
        return Ok(false);
    }
    let key = GlyphMaskKey {
        shape: glyph.shape,
        sx: transform.sx.to_bits(),
        ky: transform.ky.to_bits(),
        kx: transform.kx.to_bits(),
        sy: transform.sy.to_bits(),
    };
    let hit = GLYPH_CACHE.with(|cache| {
        let cache = cache.borrow();
        let Some(entry) = cache.masks.get(&key).copied() else {
            return false;
        };
        let start = entry.offset;
        let end = start + entry.width as usize * entry.height as usize;
        blit_glyph_mask(
            canvas,
            &cache.data[start..end],
            entry.width,
            entry.height,
            entry.left,
            entry.top,
            snapped_x,
            snapped_y,
            fill,
            mask,
        );
        true
    });
    if hit {
        if render_cancelled() {
            return Err(RenderError::cancelled());
        }
        return Ok(true);
    }
    let (path, relative) = match source {
        GlyphPathSource::Segments(segments) => {
            let Some(path) = build_path(segments) else {
                return Ok(false);
            };
            let relative = Transform::from_row(
                transform.sx,
                transform.ky,
                transform.kx,
                transform.sy,
                transform.tx - snapped_x as f32,
                transform.ty - snapped_y as f32,
            );
            (path, relative)
        }
        GlyphPathSource::Outline(outline) => {
            let Some(path) = build_clip_path_segments(&outline.segments) else {
                return Ok(false);
            };
            let relative = Transform::from_row(
                transform.sx,
                transform.ky,
                transform.kx,
                transform.sy,
                0.0,
                0.0,
            );
            (path, relative)
        }
    };
    let Some(device) = path.transform(relative) else {
        return Ok(false);
    };
    let bounds = device.bounds();
    let left = bounds.left().floor() as i32;
    let top = bounds.top().floor() as i32;
    let width = bounds.right().ceil() as i32 - left;
    let height = bounds.bottom().ceil() as i32 - top;
    if width <= 0 || height <= 0 || width > 4096 || height > 4096 {
        return Ok(false);
    }
    let local = Transform::from_row(1.0, 0.0, 0.0, 1.0, -left as f32, -top as f32);
    let Some(mut glyph_mask) = ScratchMask::take(width as u32, height as u32) else {
        return Ok(false);
    };
    if exact_aa_enabled() {
        glyph_mask.fill_path_exact_aa(&device, FillRule::Winding, true, local);
    } else {
        glyph_mask.fill_path(&device, FillRule::Winding, true, local);
    }
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    let bytes = glyph_mask.data().len();
    let entry = GLYPH_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.reserve(bytes);
        let entry = GlyphMaskEntry {
            offset: cache.data.len(),
            width: width as u32,
            height: height as u32,
            left,
            top,
        };
        cache.data.extend_from_slice(glyph_mask.data());
        cache.masks.insert(key, entry);
        cache.bytes += bytes;
        entry
    });
    GLYPH_CACHE.with(|cache| {
        let cache = cache.borrow();
        let start = entry.offset;
        let end = start + entry.width as usize * entry.height as usize;
        blit_glyph_mask(
            canvas,
            &cache.data[start..end],
            entry.width,
            entry.height,
            entry.left,
            entry.top,
            snapped_x,
            snapped_y,
            fill,
            mask,
        );
    });
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    Ok(true)
}

pub(crate) fn draw_glyph_run(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    ops: &[DrawOp],
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
    clip: Option<DeviceClip>,
    root: bool,
) -> Result<(), RenderError> {
    // Fill and stroke ops of one glyph share the origin/advance; collect the
    // distinct glyphs in run order for the advance correction.
    let mut glyphs = take_scratch_vec(&GLYPH_RUN_SCRATCH, ops.len());
    for op in ops {
        if let Some(glyph) = op_glyph(op) {
            if glyphs
                .last()
                .is_none_or(|last| last.origin != glyph.origin || last.advance != glyph.advance)
            {
                glyphs.push(*glyph);
            }
        }
    }
    let mut shifts = take_scratch_vec(&GLYPH_SHIFT_SCRATCH, glyphs.len());
    shifts.resize(glyphs.len(), (0.0, 0.0));
    fill_glyph_run_shifts(glyphs.as_slice(), transform, viewport, &mut shifts);
    let mut cursor = 0usize;
    for (op_index, op) in ops.iter().enumerate() {
        if op_index & 31 == 0 && render_cancelled() {
            return Err(RenderError::cancelled());
        }
        let Some(glyph) = op_glyph(op) else {
            draw_op(canvas, op, transform, viewport, mask, clip, root)?;
            continue;
        };
        let matches = |candidate: &crate::GlyphSnap| {
            candidate.origin == glyph.origin && candidate.advance == glyph.advance
        };
        let index = if glyphs.get(cursor).is_some_and(matches) {
            cursor
        } else if glyphs.get(cursor + 1).is_some_and(matches) {
            cursor += 1;
            cursor
        } else {
            glyphs.iter().position(matches).unwrap_or(0)
        };
        let (device_dx, device_dy) = shifts[index];
        let mut device_origin = tiny_skia::Point::from_xy(
            glyph.origin.x as f32 / 1_000_000.0,
            glyph.origin.y as f32 / 1_000_000.0,
        );
        transform.map_point(&mut device_origin);
        let snapped_x = (device_origin.x + device_dx).round() as i32;
        let snapped_y = (device_origin.y + device_dy).round() as i32;
        let shifted;
        let effective = if device_dx.abs() < 1e-4 && device_dy.abs() < 1e-4 {
            op
        } else {
            let (page_dx, page_dy) = page_delta(transform, device_dx, device_dy);
            let mut copy = op.clone();
            match &mut copy {
                DrawOp::Path { segments, .. } => {
                    translate_segments(segments, page_dx, page_dy);
                }
                DrawOp::GlyphPath { glyph, .. } => {
                    glyph.origin.x += (page_dx * 1_000_000.0).round() as i64;
                    glyph.origin.y += (page_dy * 1_000_000.0).round() as i64;
                }
                _ => {}
            }
            shifted = copy;
            &shifted
        };
        if draw_glyph_cached(
            canvas, effective, *glyph, snapped_x, snapped_y, transform, viewport, mask,
        )? {
            continue;
        }
        draw_op(canvas, effective, transform, viewport, mask, clip, root)?;
    }
    // A single op can outlive the deadline (large image decode/draw); report
    // cancellation even when it was the last op in the list.
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    Ok(())
}

/// A device-space translation expressed in page units, for a snapped glyph.
pub(crate) fn page_delta(transform: Transform, dx: f32, dy: f32) -> (f32, f32) {
    let Some(inverse) = transform.invert() else {
        return (dx, dy);
    };
    let mut zero = tiny_skia::Point::from_xy(0.0, 0.0);
    inverse.map_point(&mut zero);
    let mut delta = tiny_skia::Point::from_xy(dx, dy);
    inverse.map_point(&mut delta);
    (delta.x - zero.x, delta.y - zero.y)
}

pub(crate) fn translate_segments(segments: &mut [PathSegment], dx: f32, dy: f32) {
    let dx = (dx * 1_000_000.0).round() as i64;
    let dy = (dy * 1_000_000.0).round() as i64;
    let shift = |point: &mut Point| {
        point.x += dx;
        point.y += dy;
    };
    for segment in segments {
        match segment {
            PathSegment::MoveTo(point) | PathSegment::LineTo(point) => shift(point),
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                shift(control1);
                shift(control2);
                shift(to);
            }
            PathSegment::Close => {}
        }
    }
}

/// pdfium's text coverage gamma table (cfx_renderdevice.cpp:94-113), used
/// when blending FreeType glyph coverage.
use torcular_display::TEXT_GAMMA;

#[allow(clippy::too_many_arguments)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ClipMaskKey {
    width: u32,
    height: u32,
    lo: u64,
    hi: u64,
}

struct ClipMaskCache {
    entries: HashMap<ClipMaskKey, Arc<Mask>, FastBuildHasher>,
    order: VecDeque<ClipMaskKey>,
    bytes: usize,
}

const CLIP_MASK_CACHE_BYTES: usize = 8 * 1024 * 1024;
const CLIP_MASK_CACHE_ENTRIES: usize = 8192;
const CLIP_MASK_CACHE_MAX_MASK: usize = 256 * 1024;

thread_local! {
    static CLIP_MASK_CACHE: RefCell<ClipMaskCache> = RefCell::new(ClipMaskCache {
        entries: HashMap::default(),
        order: VecDeque::new(),
        bytes: 0,
    });
}

fn mix_clip_hash(lo: &mut u64, hi: &mut u64, value: u64) {
    const PRIME1: u64 = 0x0000_0100_0000_01b3;
    const PRIME2: u64 = 0x9e37_79b9_7f4a_7c15;
    *lo = (*lo ^ value).wrapping_mul(PRIME1);
    *hi = (*hi ^ value.rotate_left(17)).wrapping_mul(PRIME2);
}

fn hash_clip_point(lo: &mut u64, hi: &mut u64, transform: Transform, x: f32, y: f32) {
    let mut point = tiny_skia::Point::from_xy(x, y);
    transform.map_point(&mut point);
    mix_clip_hash(lo, hi, u64::from(point.x.to_bits()));
    mix_clip_hash(lo, hi, u64::from(point.y.to_bits()));
}

fn clip_mask_key(
    segments: &crate::ClipPath,
    bbox: Rect,
    even_odd: bool,
    transform: Transform,
    width: u32,
    height: u32,
) -> Option<ClipMaskKey> {
    let mut lo = 0xcbf2_9ce4_8422_2325u64;
    let mut hi = 0x9e37_79b9_7f4a_7c15u64;
    mix_clip_hash(&mut lo, &mut hi, u64::from(width));
    mix_clip_hash(&mut lo, &mut hi, u64::from(height));
    mix_clip_hash(&mut lo, &mut hi, u64::from(even_odd));
    for (index, segment) in segments.iter().enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            return None;
        }
        match segment {
            torcular_display::PathSegment::MoveTo(point) => {
                mix_clip_hash(&mut lo, &mut hi, 0);
                hash_clip_point(&mut lo, &mut hi, transform, point.x, point.y);
            }
            torcular_display::PathSegment::LineTo(point) => {
                mix_clip_hash(&mut lo, &mut hi, 1);
                hash_clip_point(&mut lo, &mut hi, transform, point.x, point.y);
            }
            torcular_display::PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                mix_clip_hash(&mut lo, &mut hi, 2);
                hash_clip_point(&mut lo, &mut hi, transform, control1.x, control1.y);
                hash_clip_point(&mut lo, &mut hi, transform, control2.x, control2.y);
                hash_clip_point(&mut lo, &mut hi, transform, to.x, to.y);
            }
            torcular_display::PathSegment::Close => {
                mix_clip_hash(&mut lo, &mut hi, 3);
            }
        }
    }
    // Include the transformed bbox as well: a path that fails to build falls
    // back to its bbox rectangle, and two distinct paths can share points.
    let corners = [
        (
            bbox.left as f32 / 1_000_000.0,
            bbox.bottom as f32 / 1_000_000.0,
        ),
        (
            bbox.right as f32 / 1_000_000.0,
            bbox.bottom as f32 / 1_000_000.0,
        ),
        (
            bbox.right as f32 / 1_000_000.0,
            bbox.top as f32 / 1_000_000.0,
        ),
        (
            bbox.left as f32 / 1_000_000.0,
            bbox.top as f32 / 1_000_000.0,
        ),
    ];
    for (x, y) in corners {
        hash_clip_point(&mut lo, &mut hi, transform, x, y);
    }
    Some(ClipMaskKey {
        width,
        height,
        lo,
        hi,
    })
}

fn clip_mask_cache_get(key: &ClipMaskKey) -> Option<Arc<Mask>> {
    CLIP_MASK_CACHE.with(|cache| cache.borrow().entries.get(key).cloned())
}

fn clip_mask_cache_insert(key: ClipMaskKey, mask: &Mask) {
    let bytes = mask.data().len();
    if bytes == 0 || bytes > CLIP_MASK_CACHE_MAX_MASK {
        return;
    }
    CLIP_MASK_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.entries.contains_key(&key) {
            return;
        }
        while cache.bytes + bytes > CLIP_MASK_CACHE_BYTES
            || cache.entries.len() >= CLIP_MASK_CACHE_ENTRIES
        {
            let Some(old) = cache.order.pop_front() else {
                break;
            };
            if let Some(entry) = cache.entries.remove(&old) {
                cache.bytes = cache.bytes.saturating_sub(entry.data().len());
            }
        }
        cache.bytes += bytes;
        cache.entries.insert(key, Arc::new(mask.clone()));
        cache.order.push_back(key);
    });
}

fn pixmap_is_opaque(pixmap: PixmapRef) -> bool {
    let (pixels, _) = pixmap.data().as_chunks::<4>();
    pixels.iter().all(|pixel| pixel[3] == 255)
}

/// Copies an opaque pixmap onto the canvas at an integer translation.  For a
/// fully opaque source with Normal blend, opacity 1 and no mask, SourceOver
/// is an exact replacement, so the pipeline and path setup are unnecessary.
fn blit_opaque_pixmap(canvas: &mut tiny_skia::PixmapMut<'_>, source: PixmapRef, x: i32, y: i32) {
    let canvas_w = canvas.width() as i32;
    let canvas_h = canvas.height() as i32;
    let source_w = source.width() as i32;
    let source_h = source.height() as i32;
    let left = x.max(0);
    let top = y.max(0);
    let right = (x + source_w).min(canvas_w);
    let bottom = (y + source_h).min(canvas_h);
    if left >= right || top >= bottom {
        return;
    }
    let start_x = (left - x) as usize;
    let start_y = (top - y) as usize;
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let src = source.data();
    let src_stride = source_w as usize * 4;
    let dst_stride = canvas_w as usize * 4;
    let dst = canvas.data_mut();
    for row in 0..height {
        if row & 15 == 0 && render_cancelled() {
            return;
        }
        let s_off = (start_y + row) * src_stride + start_x * 4;
        let d_off = (top as usize + row) * dst_stride + left as usize * 4;
        dst[d_off..d_off + width * 4].copy_from_slice(&src[s_off..s_off + width * 4]);
    }
}

/// Masked SourceOver for an opaque pixmap at an integer translation.  Mirrors
/// tiny-skia's high-precision pipeline for a `Pattern` shader: normalize to
/// f32, multiply by the 8-bit mask, blend SourceOver, then round to 8 bits.
/// Returns false when the mask does not cover the canvas (caller falls back).
fn blit_opaque_pixmap_masked(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    source: PixmapRef,
    x: i32,
    y: i32,
    mask: &tiny_skia::Mask,
) -> bool {
    let canvas_w = canvas.width();
    let canvas_h = canvas.height();
    if mask.width() != canvas_w || mask.height() != canvas_h {
        return false;
    }
    let source_w = source.width() as i32;
    let source_h = source.height() as i32;
    let left = x.max(0);
    let top = y.max(0);
    let right = (x + source_w).min(canvas_w as i32);
    let bottom = (y + source_h).min(canvas_h as i32);
    if left >= right || top >= bottom {
        return true;
    }
    const FACTOR: f32 = 1.0 / 255.0;
    const COVERAGE: [f32; 256] = {
        let mut table = [0.0f32; 256];
        let mut index = 0;
        while index < 256 {
            table[index] = index as f32 / 255.0;
            index += 1;
        }
        table
    };
    let round_u8 = |value: f32| -> u8 { (value.max(0.0).min(1.0) * 255.0).round_ties_even() as u8 };
    let start_x = (left - x) as usize;
    let start_y = (top - y) as usize;
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let src = source.data();
    let src_stride = source_w as usize * 4;
    let dst_stride = canvas_w as usize * 4;
    let mask_data = mask.data();
    let dst = canvas.data_mut();
    const COLUMN_CHUNK: usize = 4096;
    for row in 0..height {
        if row & 15 == 0 && render_cancelled() {
            return false;
        }
        let sy = start_y + row;
        let cy = top as usize + row;
        let s_row = sy * src_stride + start_x * 4;
        let d_row = cy * dst_stride + left as usize * 4;
        let m_row = cy * canvas_w as usize + left as usize;
        for column_start in (0..width).step_by(COLUMN_CHUNK) {
            if column_start != 0 && render_cancelled() {
                return false;
            }
            let column_end = (column_start + COLUMN_CHUNK).min(width);
            for column in column_start..column_end {
                let coverage = mask_data[m_row + column];
                if coverage == 0 {
                    continue;
                }
                let source_pixel = &src[s_row + column * 4..s_row + column * 4 + 4];
                if coverage == 255 {
                    let d_off = d_row + column * 4;
                    dst[d_off..d_off + 4].copy_from_slice(source_pixel);
                    continue;
                }
                let c = COVERAGE[coverage as usize];
                let s_r = (source_pixel[0] as f32 * FACTOR) * c;
                let s_g = (source_pixel[1] as f32 * FACTOR) * c;
                let s_b = (source_pixel[2] as f32 * FACTOR) * c;
                let s_a = (source_pixel[3] as f32 * FACTOR) * c;
                let dest = &mut dst[d_row + column * 4..d_row + column * 4 + 4];
                let inv = 1.0 - s_a;
                let d_r = dest[0] as f32 * FACTOR;
                let d_g = dest[1] as f32 * FACTOR;
                let d_b = dest[2] as f32 * FACTOR;
                let d_a = dest[3] as f32 * FACTOR;
                dest[0] = round_u8(d_r * inv + s_r);
                dest[1] = round_u8(d_g * inv + s_g);
                dest[2] = round_u8(d_b * inv + s_b);
                dest[3] = round_u8(d_a * inv + s_a);
            }
        }
    }
    true
}

/// Unmasked SourceOver for a possibly-transparent pixmap at an integer
/// translation, mirroring tiny-skia's high-precision pattern pipeline.  Only
/// worth using for small pixmaps where compiling a pipeline per draw costs
/// more than the scalar loop.
fn blit_pixmap_source_over(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    source: PixmapRef,
    x: i32,
    y: i32,
) -> bool {
    let canvas_w = canvas.width() as i32;
    let canvas_h = canvas.height() as i32;
    let source_w = source.width() as i32;
    let source_h = source.height() as i32;
    let left = x.max(0);
    let top = y.max(0);
    let right = (x + source_w).min(canvas_w);
    let bottom = (y + source_h).min(canvas_h);
    if left >= right || top >= bottom {
        return true;
    }
    const FACTOR: f32 = 1.0 / 255.0;
    let round_u8 = |value: f32| -> u8 { (value.max(0.0).min(1.0) * 255.0).round_ties_even() as u8 };
    let start_x = (left - x) as usize;
    let start_y = (top - y) as usize;
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let src = source.data();
    let src_stride = source_w as usize * 4;
    let dst_stride = canvas_w as usize * 4;
    let dst = canvas.data_mut();
    const COLUMN_CHUNK: usize = 4096;
    for row in 0..height {
        if row & 15 == 0 && render_cancelled() {
            return false;
        }
        let sy = start_y + row;
        let cy = top as usize + row;
        let s_row = sy * src_stride + start_x * 4;
        let d_row = cy * dst_stride + left as usize * 4;
        for column_start in (0..width).step_by(COLUMN_CHUNK) {
            if column_start != 0 && render_cancelled() {
                return false;
            }
            let column_end = (column_start + COLUMN_CHUNK).min(width);
            for column in column_start..column_end {
                let source_pixel = &src[s_row + column * 4..s_row + column * 4 + 4];
                if source_pixel[3] == 0 {
                    continue;
                }
                if source_pixel[3] == 255 {
                    let d_off = d_row + column * 4;
                    dst[d_off..d_off + 4].copy_from_slice(source_pixel);
                    continue;
                }
                let s_r = source_pixel[0] as f32 * FACTOR;
                let s_g = source_pixel[1] as f32 * FACTOR;
                let s_b = source_pixel[2] as f32 * FACTOR;
                let s_a = source_pixel[3] as f32 * FACTOR;
                let dest = &mut dst[d_row + column * 4..d_row + column * 4 + 4];
                let inv = 1.0 - s_a;
                let d_r = dest[0] as f32 * FACTOR;
                let d_g = dest[1] as f32 * FACTOR;
                let d_b = dest[2] as f32 * FACTOR;
                let d_a = dest[3] as f32 * FACTOR;
                dest[0] = round_u8(d_r * inv + s_r);
                dest[1] = round_u8(d_g * inv + s_g);
                dest[2] = round_u8(d_b * inv + s_b);
                dest[3] = round_u8(d_a * inv + s_a);
            }
        }
    }
    true
}

pub(crate) fn draw_op(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    op: &DrawOp,
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
    clip: Option<DeviceClip>,
    root: bool,
) -> Result<(), RenderError> {
    draw_op_inner(canvas, op, transform, viewport, mask, clip, root)?;
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    Ok(())
}

fn layer_error(error: LayerError) -> RenderError {
    match error {
        LayerError::Cancelled => RenderError::cancelled(),
        LayerError::Allocate => RenderError {
            message: "cannot allocate a cropped layer".to_string(),
        },
    }
}

fn draw_op_inner(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    op: &DrawOp,
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
    clip: Option<DeviceClip>,
    root: bool,
) -> Result<(), RenderError> {
    match op {
        DrawOp::Glyph {
            face,
            face_index,
            gid,
            hinted,
            mm_weight,
            mm_width,
            linear,
            origin,
            fill,
            blend,
            ..
        } => {
            #[cfg(feature = "freetype-text")]
            {
                let page_linear =
                    Transform::from_row(linear[0], linear[1], linear[2], linear[3], 0.0, 0.0);
                let device = page_linear.pre_concat(transform);
                // Op geometry is stored in micro-points; the transform maps
                // page points to device pixels.
                let mut device_origin = tiny_skia::Point::from_xy(
                    origin.x as f32 / 1_000_000.0,
                    origin.y as f32 / 1_000_000.0,
                );
                transform.map_point(&mut device_origin);
                // pdfium floors the LCD glyph origin to the integer pixel
                // (`CFX_RenderDevice::DrawDeviceText`) and records the
                // fractional part of the device position as a subpixel
                // channel phase; FreeType always renders on the integer grid.
                let floor_x = device_origin.x.floor();
                // `static_cast<int>(glyph.device_origin_.x * 3) % 3`.
                let phase = ((device_origin.x * 3.0) as i32) % 3;
                let mm = (*mm_weight > 0).then_some((*mm_weight, *mm_width));
                GLYPH_BITMAP_SCRATCH.with(|cell| -> Result<(), RenderError> {
                    let mut glyph_data = cell.borrow_mut();
                    let bitmap = torcular_freetype::glyph_bitmap_mm_into(
                        face.as_slice(),
                        *face_index,
                        *gid,
                        glyph_bitmap_matrix(device, viewport.rotate % 180 == 90),
                        *hinted,
                        true,
                        mm,
                        &mut glyph_data,
                    );
                    if let Some(bitmap) = bitmap {
                        // pdfium renders the glyph as an LCD bitmap and, when
                        // `normalize` is set (its display default), averages the
                        // three subpixel channels before the gamma blend.
                        let w = bitmap.width / 3;
                        let h = bitmap.rows;
                        if w > 0 && h > 0 {
                            if let Some(mut pixmap) = ScratchPixmap::take_uncleared(w, h) {
                                let dx = floor_x as i32 + bitmap.left;
                                // Column where bitmap column 0 lands in device
                                // space.  pdfium's `start_col = max(point.x, 0)`
                                // makes the first visible column special when the
                                // glyph is clipped against the left edge.
                                let clipped = dx < 0;
                                let first = if clipped { (-dx) as u32 } else { 0 };
                                let average = |offset: usize| -> u8 {
                                    let sum = u16::from(bitmap.data[offset])
                                        + u16::from(bitmap.data[offset + 1])
                                        + u16::from(bitmap.data[offset + 2]);
                                    (sum / 3) as u8
                                };
                                let fill_alpha = (fill[3].clamp(0.0, 1.0) * 255.0).round() as u16;
                                {
                                    let data = pixmap.data_mut();
                                    let hidden = first.min(w) as usize * 4;
                                    if hidden > 0 {
                                        for row in data.chunks_exact_mut(w as usize * 4) {
                                            row[..hidden].fill(0);
                                        }
                                    }
                                    for row in 0..h as usize {
                                        if row & 15 == 0 && render_cancelled() {
                                            return Err(RenderError::cancelled());
                                        }
                                        let row_base = row * bitmap.pitch as usize;
                                        // Columns left of `start_col` are clipped; the
                                        // compositor only walks the visible span.
                                        for col in first..w {
                                            let offset = row_base + col as usize * 3;
                                            // CFX_RenderDevice::DrawNormalTextHelper:
                                            // the phase decides which neighbouring
                                            // subpixels feed the first pixel column and
                                            // the rest of the run.
                                            let coverage = if phase == 0 {
                                                average(offset)
                                            } else if phase == 1 {
                                                if col == first {
                                                    if clipped {
                                                        average(offset - 1)
                                                    } else {
                                                        ((u16::from(bitmap.data[offset])
                                                            + u16::from(bitmap.data[offset + 1]))
                                                            / 3)
                                                            as u8
                                                    }
                                                } else {
                                                    average(offset - 1)
                                                }
                                            } else if col == first {
                                                if clipped {
                                                    average(offset - 2)
                                                } else {
                                                    bitmap.data[offset] / 3
                                                }
                                            } else {
                                                average(offset - 2)
                                            };
                                            // CalcAlpha(TextGammaAdjust(coverage),
                                            // fill_alpha) truncates like pdfium.
                                            let alpha = (u16::from(TEXT_GAMMA[coverage as usize])
                                                * fill_alpha
                                                / 255)
                                                as f32;
                                            let alpha = alpha / 255.0;
                                            let index = (row * w as usize + col as usize) * 4;
                                            data[index] = (fill[0] * alpha * 255.0).round() as u8;
                                            data[index + 1] =
                                                (fill[1] * alpha * 255.0).round() as u8;
                                            data[index + 2] =
                                                (fill[2] * alpha * 255.0).round() as u8;
                                            data[index + 3] = (alpha * 255.0).round() as u8;
                                        }
                                    }
                                }
                                let dy = device_origin.y.round() as i32 - bitmap.top;
                                canvas.draw_pixmap(
                                    dx,
                                    dy,
                                    pixmap.as_ref(),
                                    &tiny_skia::PixmapPaint {
                                        opacity: 1.0,
                                        blend_mode: blend_mode(*blend),
                                        quality: tiny_skia::FilterQuality::Nearest,
                                    },
                                    Transform::identity(),
                                    mask,
                                );
                            }
                        }
                    }
                    Ok(())
                })?;
            }
        }
        DrawOp::GlyphPath {
            outline,
            fill,
            blend,
            glyph,
            ..
        } => {
            let origin = glyph.origin;
            let Some(path) = build_clip_path_segments(&outline.segments) else {
                return Ok(());
            };
            if let Some(color) = fill {
                let mut paint = Paint::default();
                paint.set_color(color_from(*color));
                paint.blend_mode = blend_mode(*blend);
                paint.anti_alias = true;
                // The outline is normalised to the glyph origin; place it by
                // mapping that origin through the page transform and keeping
                // the transform's linear part for the outline points.
                let mut mapped = tiny_skia::Point::from_xy(
                    origin.x as f32 / 1_000_000.0,
                    origin.y as f32 / 1_000_000.0,
                );
                transform.map_point(&mut mapped);
                let placed = Transform::from_row(
                    transform.sx,
                    transform.ky,
                    transform.kx,
                    transform.sy,
                    mapped.x,
                    mapped.y,
                );
                fill_path_with_aa(canvas, &path, &paint, FillRule::Winding, placed, mask);
            }
        }
        DrawOp::Path {
            segments,
            fill,
            stroke,
            width,
            stroke_style,
            even_odd,
            blend,
            glyph,
            rect_aa,
            ..
        } => {
            // Glyph-origin snapping is applied by `draw_glyph_run` before a
            // run reaches this arm.
            // A painting operator after only a `m` (or a path whose points
            // collapse) has no geometry: PDF 32000-1 8.5.3.1 leaves nothing
            // to paint, and pdfium skips the path rather than failing the
            // page (cpdf_renderstatus.cpp DrawPath no-ops on an empty path).
            let Some(path) = build_path(segments) else {
                return Ok(());
            };
            if let Some(color) = fill {
                let mut paint = Paint::default();
                paint.set_color(color_from(*color));
                paint.blend_mode = blend_mode(*blend);
                paint.anti_alias = true;
                let rule = if *even_odd {
                    FillRule::EvenOdd
                } else {
                    FillRule::Winding
                };
                // A filled, unstroked rectangle is not antialiased by pdfium:
                // it snaps its edges to whole pixels (snapped_fill_rect).
                // Glyph outlines are exempt because pdfium rasterises text
                // from glyph bitmaps, and a Type3 CharProc is exempt because
                // pdfium renders that form with rect_aa set
                // (cpdf_renderstatus.cpp:1043), so a CharProc filling a
                // rectangle stays antialiased.
                let snapped = if stroke.is_none() && glyph.is_none() && !*rect_aa {
                    snapped_fill_rect(segments, transform)
                } else {
                    None
                };
                match snapped {
                    Some(rect) => {
                        paint.anti_alias = false;
                        canvas.fill_rect(rect, &paint, Transform::identity(), mask);
                    }
                    None => fill_path_with_aa(canvas, &path, &paint, rule, transform, mask),
                }
            }
            if let Some(color) = stroke {
                let mut paint = Paint::default();
                paint.set_color(color_from(**color));
                paint.blend_mode = blend_mode(*blend);
                paint.anti_alias = true;
                let spec = stroke_spec(*width, stroke_style.as_deref(), viewport);
                // A non-uniform CTM gives the pen an elliptical shape: pdfium
                // strokes in the isotropic space and distorts the outline
                // with the residual matrix (`cfx_agg_devicedriver.cpp:1656-1676`).
                // Build that outline here; dashes keep the circular pen.
                let residual = stroke_style.as_ref().and_then(|style| style.residual);
                let dashed = stroke_style
                    .as_ref()
                    .is_some_and(|style| !style.dash.is_empty());
                match residual.filter(|_| !dashed) {
                    Some(residual) => match anisotropic_outline(&path, residual, &spec) {
                        Some(outline) => fill_path_with_aa(
                            canvas,
                            &outline,
                            &paint,
                            FillRule::Winding,
                            transform,
                            mask,
                        ),
                        None => stroke_path_with_aa(canvas, &path, &paint, &spec, transform, mask),
                    },
                    None => stroke_path_with_aa(canvas, &path, &paint, &spec, transform, mask),
                };
            }
        }
        DrawOp::GlyphRun { bbox, .. } => {
            // Text placeholder: a faint box at the exact layout geometry.
            // It makes a wrong origin or advance visible without pretending
            // to be a glyph.
            let rect = rect_path(*bbox);
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(0, 0, 0, 20));
            paint.anti_alias = true;
            canvas.fill_path(&rect, &paint, FillRule::Winding, transform, mask);
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(0, 0, 0, 40));
            let stroke = Stroke {
                width: 0.3,
                ..Stroke::default()
            };
            canvas.stroke_path(&rect, &paint, &stroke, transform, mask);
        }
        DrawOp::Image {
            bbox,
            image,
            matrix,
            tint,
            ink,
            intent,
            bpc,
            alpha,
            blend,
        } => {
            // pdfium's image renderer sets a Darken hint for DeviceCMYK
            // images on its direct path (cpdf_imagerenderer.cpp:177-184), but
            // the AGG device paints them with the image's own blend: a white
            // CMYK image over a blue page comes out white in pdfium, pdf.js
            // and MuPDF.  Emulating the hint darkened every CMYK image that
            // had content beneath it, and cost the 125944523 cover band
            // 0.0013 MAE against pdfium.
            let Some(base) = decode_image_cached(image, *ink, *intent, Bpc::from(*bpc)) else {
                if render_cancelled() {
                    return Err(RenderError::cancelled());
                }
                return Ok(());
            };
            {
                let tinted = match tint.as_ref() {
                    Some(tint) => {
                        let Some(mut pixmap) =
                            ScratchPixmap::take_uncleared(base.width(), base.height())
                        else {
                            return Err(RenderError {
                                message: "cannot allocate a tinted image".to_string(),
                            });
                        };
                        pixmap.data_mut().copy_from_slice(base.data());
                        let red = (tint[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                        let green = (tint[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                        let blue = (tint[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                        let tint_alpha = tint[3].clamp(0.0, 1.0);
                        let mut cancelled = false;
                        for (chunk_index, chunk) in pixmap
                            .data_mut()
                            .as_chunks_mut::<4>()
                            .0
                            .chunks_mut(4096)
                            .enumerate()
                        {
                            if chunk_index != 0 && render_cancelled() {
                                cancelled = true;
                                break;
                            }
                            for pixel in chunk {
                                // The pixmap is premultiplied, so the tint scales by
                                // the pixel's coverage; writing the straight colour
                                // makes partial coverage add instead of blend.
                                let alpha = (f32::from(pixel[3]) * tint_alpha).round() as u8;
                                let scale = u32::from(alpha);
                                pixel[0] = ((u32::from(red) * scale + 127) / 255) as u8;
                                pixel[1] = ((u32::from(green) * scale + 127) / 255) as u8;
                                pixel[2] = ((u32::from(blue) * scale + 127) / 255) as u8;
                                pixel[3] = alpha;
                            }
                        }
                        if cancelled {
                            return Err(RenderError::cancelled());
                        }
                        Some(pixmap)
                    }
                    None => None,
                };
                let pixmap: &Pixmap = match tinted.as_ref() {
                    Some(tinted) => tinted.pixmap(),
                    None => base.as_ref(),
                };
                let opacity = if tint.is_some() {
                    1.0
                } else {
                    alpha.clamp(0.0, 1.0)
                };
                let a = matrix[0];
                let b = matrix[1];
                let c = matrix[2];
                let d = matrix[3];
                let axis_aligned = b.abs() < 1e-4 && c.abs() < 1e-4;
                if !axis_aligned {
                    // Rotated/skewed image: let the skia transform place the
                    // pixels.  The stretch engine below only represents an
                    // axis-aligned destination.
                    let page_from_unit = Transform::from_row(a, b, c, d, matrix[4], matrix[5]);
                    let unit_from_pixel = Transform::from_row(
                        1.0 / pixmap.width() as f32,
                        0.0,
                        0.0,
                        -1.0 / pixmap.height() as f32,
                        0.0,
                        1.0,
                    );
                    let mut image_transform = transform
                        .pre_concat(page_from_unit)
                        .pre_concat(unit_from_pixel);
                    // Bilinear sampling reads pixel centres, so a quad
                    // thinner than one device pixel falls between them and
                    // paints nothing at all (a 1x1 stencil stretched to a
                    // 0.48 px rule - bjorner-vdm-ipsj-20oct06 draws three of
                    // them).  Both references snap such a rect out to its
                    // whole-pixel bounds instead: widen the quad about its
                    // centre so it covers the same rows/columns the axis-
                    // aligned path's floor/ceil would.
                    // image_transform maps source PIXELS to device space, so
                    // the quad to measure is the pixel rectangle.  Measuring
                    // the unit square made every image larger than one device
                    // pixel look sub-pixel and inflated it by 1 / (its own
                    // device size per pixel): a 67x67 icon drawn 12.65 px
                    // wide came out 67 px wide.
                    let image_width = pixmap.width() as f32;
                    let image_height = pixmap.height() as f32;
                    let mut corners = [
                        tiny_skia::Point::from_xy(0.0, 0.0),
                        tiny_skia::Point::from_xy(image_width, 0.0),
                        tiny_skia::Point::from_xy(image_width, image_height),
                        tiny_skia::Point::from_xy(0.0, image_height),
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
                    let (span_x, span_y) = (max_x - min_x, max_y - min_y);
                    let want_x = (max_x.ceil() - min_x.floor()).max(span_x);
                    let want_y = (max_y.ceil() - min_y.floor()).max(span_y);
                    let degenerate = span_x < 1.0 || span_y < 1.0;
                    if degenerate && span_x > 0.0 && span_y > 0.0 {
                        let want_x = want_x.max(span_x);
                        let want_y = want_y.max(span_y);
                        let (centre_x, centre_y) = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0);
                        let scale_x = want_x / span_x;
                        let scale_y = want_y / span_y;
                        image_transform = image_transform
                            .post_concat(Transform::from_translate(-centre_x, -centre_y))
                            .post_concat(Transform::from_scale(scale_x, scale_y))
                            .post_concat(Transform::from_translate(centre_x, centre_y));
                    }
                    // A masked image is composited in a layer of its own:
                    // draw the image, knock the /SMask (or /Mask) into its
                    // alpha with DestinationIn at the same device resolution,
                    // then put the layer on the page.  pdf.js does the same
                    // with destination-in on an offscreen canvas; masking at
                    // source resolution first resamples the mask and a
                    // sheared Type3 glyph came out as a dark slab.
                    if let Some(layer) =
                        masked_layer(canvas, pixmap.as_ref(), image, image_transform)
                    {
                        canvas.draw_pixmap(
                            layer.0,
                            layer.1,
                            layer.2.as_ref(),
                            &PixmapPaint {
                                opacity,
                                blend_mode: blend_mode(*blend),
                                quality: tiny_skia::FilterQuality::Bilinear,
                            },
                            Transform::identity(),
                            mask,
                        );
                        return Ok(());
                    }
                    canvas.draw_pixmap(
                        0,
                        0,
                        pixmap.as_ref(),
                        &PixmapPaint {
                            opacity,
                            blend_mode: blend_mode(*blend),
                            quality: tiny_skia::FilterQuality::Bilinear,
                        },
                        image_transform,
                        mask,
                    );
                    return Ok(());
                }
                let left = bbox.left as f32 / 1_000_000.0;
                let right = bbox.right as f32 / 1_000_000.0;
                let top = bbox.top as f32 / 1_000_000.0;
                let bottom = bbox.bottom as f32 / 1_000_000.0;
                // Place through the current device transform, not the page
                // viewport: tiling cells and other sub-canvases pass a
                // translated transform while the viewport still describes
                // the page.
                let mut corner_a = tiny_skia::Point::from_xy(left, top);
                let mut corner_b = tiny_skia::Point::from_xy(right, bottom);
                transform.map_point(&mut corner_a);
                transform.map_point(&mut corner_b);
                let x0 = corner_a.x.min(corner_b.x);
                let x1 = corner_a.x.max(corner_b.x);
                let y0 = corner_a.y.min(corner_b.y);
                let y1 = corner_a.y.max(corner_b.y);
                // pdfium stretches images onto the outer integer device rect
                // (Cfx_AggImageRenderer: GetUnitRect().GetOuterRect()) and
                // resamples each axis independently: area-averaged when
                // minifying, and nearest-sampled at the destination pixel
                // centre when magnifying unless `/Interpolate` selects
                // bilinear.  Pre-scale here so the 1:1 blit is exact.
                // Snap near-integer device edges before the outer-rect
                // rounding: a tile transform carries the 1 px bleed and f32
                // matrix round-off can put a page-aligned edge at
                // 983.00006, whose ceil would grow the destination rect by
                // one pixel and resample a 1:1 image.  The tolerance matches
                // Viewport::pixel_width's integer snap.
                let snap = |value: f32| {
                    let nearest = value.round();
                    if (value - nearest).abs() < 1.0e-3 {
                        nearest
                    } else {
                        value
                    }
                };
                let dest_left = snap(x0).floor();
                let dest_top = snap(y0).floor();
                let dest_w = (snap(x1).ceil() - dest_left).max(1.0) as u32;
                let dest_h = (snap(y1).ceil() - dest_top).max(1.0) as u32;
                // CStretchEngine::Start (cstretchengine.cpp:310) force-enables
                // bilinear by geometry: dest_height / 8 < src_w * src_h /
                // dest_width (integer divisions).  It only matters on the
                // magnify axis 鈥?a minify axis keeps the area filter.
                let interpolate = image.interpolate
                    || pdfium_forces_bilinear(dest_w, dest_h, image.width, image.height);
                // pdfium DrawMaskedImage (cpdf_imagerenderer.cpp:379-427):
                // an /SMask image is drawn by stretching the base image and
                // the mask to the outer integer device rect INDEPENDENTLY,
                // unblending /Matte at device resolution against the
                // stretched mask bytes, setting the alpha from the stretched
                // mask and blitting 1:1.  Doing this exactly reproduces the
                // oracle on matte.pdf; compositing the mask at source
                // resolution first (the generic path below) interpolates a
                // different pixel.
                if tint.is_none() && (image.smask.is_some() || image.mask_image.is_some()) {
                    if draw_smask_image_exact(
                        canvas,
                        image,
                        *ink,
                        *intent,
                        Bpc::from(*bpc),
                        dest_left,
                        dest_top,
                        dest_w,
                        dest_h,
                        interpolate,
                        alpha.clamp(0.0, 1.0),
                        *blend,
                        flip_transform(a < 0.0, d < 0.0, dest_left, dest_top, dest_w, dest_h),
                        mask,
                    ) {
                        return Ok(());
                    }
                    if render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                }
                let flip_x = a < 0.0;
                let flip_y = d < 0.0;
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
                let masked_source;
                let pixmap = match apply_source_smask_scratch(pixmap, image) {
                    Some(masked) => {
                        masked_source = masked;
                        masked_source.as_ref()
                    }
                    None => pixmap.as_ref(),
                };
                if render_cancelled() {
                    return Err(RenderError::cancelled());
                }
                let stretched;
                let (pixmap, image_transform) =
                    match pdfium_stretch_scratch(pixmap, dest_w, dest_h, interpolate) {
                        Some(resampled) => {
                            stretched = resampled;
                            (
                                stretched.as_ref(),
                                Transform::from_row(sx, 0.0, 0.0, sy, tx, ty),
                            )
                        }
                        None => (
                            pixmap,
                            Transform::from_row(
                                (x1 - x0) / pixmap.width() as f32 * sx,
                                0.0,
                                0.0,
                                (y1 - y0) / pixmap.height() as f32 * sy,
                                x0,
                                y0,
                            ),
                        ),
                    };
                if render_cancelled() {
                    return Err(RenderError::cancelled());
                }
                let integer_origin = (image_transform.sx == 1.0
                    && image_transform.sy == 1.0
                    && image_transform.kx == 0.0
                    && image_transform.ky == 0.0
                    && image_transform.tx.fract() == 0.0
                    && image_transform.ty.fract() == 0.0)
                    .then_some((image_transform.tx as i32, image_transform.ty as i32));
                if let Some((ix, iy)) = integer_origin {
                    if opacity == 1.0 && *blend == crate::BlendMode::Normal {
                        match mask {
                            None => {
                                if pixmap_is_opaque(pixmap) {
                                    blit_opaque_pixmap(canvas, pixmap, ix, iy);
                                    return Ok(());
                                }
                            }
                            // The scalar masked blend avoids a per-image
                            // pipeline compile for tiny images; larger ones
                            // stay on tiny-skia's vectorised path.
                            Some(mask)
                                if u64::from(pixmap.width()) * u64::from(pixmap.height())
                                    <= 256 =>
                            {
                                if pixmap_is_opaque(pixmap)
                                    && blit_opaque_pixmap_masked(canvas, pixmap, ix, iy, mask)
                                {
                                    return Ok(());
                                }
                            }
                            Some(_) => {}
                        }
                    }
                    canvas.draw_pixmap(
                        ix,
                        iy,
                        pixmap,
                        &PixmapPaint {
                            opacity,
                            blend_mode: blend_mode(*blend),
                            quality: tiny_skia::FilterQuality::Nearest,
                        },
                        Transform::identity(),
                        mask,
                    );
                } else {
                    canvas.draw_pixmap(
                        0,
                        0,
                        pixmap,
                        &PixmapPaint {
                            opacity,
                            blend_mode: blend_mode(*blend),
                            quality: if interpolate {
                                tiny_skia::FilterQuality::Bilinear
                            } else {
                                tiny_skia::FilterQuality::Nearest
                            },
                        },
                        image_transform,
                        mask,
                    );
                }
            }
            // A failed image decode paints nothing: pdfium
            // cpdf_imagerenderer.cpp:86-88 and pdf.js canvas.js:4138-4143
            // both leave the page untouched.  A placeholder box would be
            // visible output that no reference produces.
        }
        DrawOp::TilingPattern {
            bbox,
            pattern,
            tint,
            alpha,
            blend,
        } => {
            // Rasterise the cell once into an offscreen bitmap at its outer
            // device size, then replicate it over the /XStep grid by integer
            // blits (pdfium CPDF_RenderTiling::Draw,
            // cpdf_rendertiling.cpp:82-276).
            let opacity = alpha.clamp(0.0, 1.0);
            if opacity <= 0.0 {
                return Ok(());
            }
            let pattern_to_page = Transform::from_row(
                pattern.matrix[0],
                pattern.matrix[1],
                pattern.matrix[2],
                pattern.matrix[3],
                pattern.matrix[4],
                pattern.matrix[5],
            );
            let pattern_to_device = transform.pre_concat(pattern_to_page);
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for (x, y) in [
                (pattern.bbox[0], pattern.bbox[1]),
                (pattern.bbox[0], pattern.bbox[3]),
                (pattern.bbox[2], pattern.bbox[1]),
                (pattern.bbox[2], pattern.bbox[3]),
            ] {
                let mut point = tiny_skia::Point::from_xy(x, y);
                pattern_to_device.map_point(&mut point);
                min_x = min_x.min(point.x);
                min_y = min_y.min(point.y);
                max_x = max_x.max(point.x);
                max_y = max_y.max(point.y);
            }
            let cell_width = max_x - min_x;
            let cell_height = max_y - min_y;
            let cell_w = cell_width.ceil().max(1.0) as u32;
            let cell_h = cell_height.ceil().max(1.0) as u32;
            if u64::from(cell_w) * u64::from(cell_h) > PDFIUM_STRETCH_MAX_PIXELS {
                return Ok(());
            }
            let Some(mut cell) = ScratchPixmap::take(cell_w, cell_h) else {
                return Ok(());
            };
            {
                // The cell marks are page-space operations for tile (0, 0);
                // shift them so the cell bitmap's top-left is its device
                // bbox's top-left, and stretch the cell into the whole-pixel
                // bitmap exactly as pdfium's MatchRect does
                // (cpdf_rendertiling.cpp:59-66): a 20.6 px cell becomes 21 px
                // of content, not 20.6 px of content plus a blank edge.
                let scale_x = if cell_width > 0.0 {
                    cell_w as f32 / cell_width
                } else {
                    1.0
                };
                let scale_y = if cell_height > 0.0 {
                    cell_h as f32 / cell_height
                } else {
                    1.0
                };
                let cell_transform = Transform::from_row(scale_x, 0.0, 0.0, scale_y, 0.0, 0.0)
                    .pre_concat(Transform::from_translate(-min_x, -min_y))
                    .pre_concat(transform);
                let mut cell_canvas = cell.as_mut();
                draw_ops_sub_canvas(
                    &mut cell_canvas,
                    pattern.cell.ops.as_slice(),
                    cell_transform,
                    viewport,
                    None,
                    None,
                )?;
            }
            if !pattern.colored {
                // An uncoloured cell is an alpha mask painted with the
                // pattern colour (pdfium's FXDIB_Format::k8bppMask +
                // CompositeMask path).
                let tint = tint.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let red = (tint[0].clamp(0.0, 1.0) * 255.0).round() as u32;
                let green = (tint[1].clamp(0.0, 1.0) * 255.0).round() as u32;
                let blue = (tint[2].clamp(0.0, 1.0) * 255.0).round() as u32;
                let tint_alpha = (tint[3].clamp(0.0, 1.0) * 255.0).round() as u32;
                for (chunk_index, chunk) in cell
                    .data_mut()
                    .as_chunks_mut::<4>()
                    .0
                    .chunks_mut(4096)
                    .enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                    for pixel in chunk {
                        let coverage = u32::from(pixel[3]);
                        let out_alpha = coverage * tint_alpha / 255;
                        pixel[0] = (red * out_alpha / 255) as u8;
                        pixel[1] = (green * out_alpha / 255) as u8;
                        pixel[2] = (blue * out_alpha / 255) as u8;
                        pixel[3] = out_alpha as u8;
                    }
                }
            }
            let Some(page_to_pattern) = pattern_to_page.invert() else {
                return Ok(());
            };
            let mut pattern_min_x = f64::INFINITY;
            let mut pattern_min_y = f64::INFINITY;
            let mut pattern_max_x = f64::NEG_INFINITY;
            let mut pattern_max_y = f64::NEG_INFINITY;
            for (x, y) in [
                (bbox.left, bbox.bottom),
                (bbox.left, bbox.top),
                (bbox.right, bbox.bottom),
                (bbox.right, bbox.top),
            ] {
                let mut point =
                    tiny_skia::Point::from_xy(x as f32 / 1_000_000.0, y as f32 / 1_000_000.0);
                page_to_pattern.map_point(&mut point);
                pattern_min_x = pattern_min_x.min(f64::from(point.x));
                pattern_min_y = pattern_min_y.min(f64::from(point.y));
                pattern_max_x = pattern_max_x.max(f64::from(point.x));
                pattern_max_y = pattern_max_y.max(f64::from(point.y));
            }
            let left = f64::from(pattern.bbox[0]);
            let bottom = f64::from(pattern.bbox[1]);
            let right = f64::from(pattern.bbox[2]);
            let top = f64::from(pattern.bbox[3]);
            let x_step = f64::from(pattern.x_step);
            let y_step = f64::from(pattern.y_step);
            let tile_range = |low: f64, high: f64, step: f64| -> (i64, i64) {
                let a = (low / step).ceil() as i64;
                let b = (high / step).floor() as i64;
                (a.min(b), a.max(b))
            };
            let (first_x, last_x) = tile_range(pattern_min_x - right, pattern_max_x - left, x_step);
            let (first_y, last_y) = tile_range(pattern_min_y - top, pattern_max_y - bottom, y_step);
            let tiles = (last_x - first_x + 1).saturating_mul(last_y - first_y + 1);
            if tiles <= 0 || tiles > 10_000 {
                return Ok(());
            }
            let mut origin = tiny_skia::Point::from_xy(0.0, 0.0);
            pattern_to_device.map_point(&mut origin);
            let left_offset = min_x - origin.x;
            let top_offset = min_y - origin.y;
            let mut screen_min_x = f32::INFINITY;
            let mut screen_min_y = f32::INFINITY;
            let mut screen_max_x = f32::NEG_INFINITY;
            let mut screen_max_y = f32::NEG_INFINITY;
            for (x, y) in [
                (bbox.left, bbox.bottom),
                (bbox.left, bbox.top),
                (bbox.right, bbox.bottom),
                (bbox.right, bbox.top),
            ] {
                let mut point =
                    tiny_skia::Point::from_xy(x as f32 / 1_000_000.0, y as f32 / 1_000_000.0);
                transform.map_point(&mut point);
                screen_min_x = screen_min_x.min(point.x);
                screen_min_y = screen_min_y.min(point.y);
                screen_max_x = screen_max_x.max(point.x);
                screen_max_y = screen_max_y.max(point.y);
            }
            let canvas_w = canvas.width() as f32;
            let canvas_h = canvas.height() as f32;
            let (screen_left, screen_top, screen_w, screen_h) = if screen_min_x.is_finite()
                && screen_min_y.is_finite()
                && screen_max_x.is_finite()
                && screen_max_y.is_finite()
            {
                let left = screen_min_x.floor().max(0.0).min(canvas_w);
                let top = screen_min_y.floor().max(0.0).min(canvas_h);
                let right = screen_max_x.ceil().max(0.0).min(canvas_w);
                let bottom = screen_max_y.ceil().max(0.0).min(canvas_h);
                let left = left as u32;
                let top = top as u32;
                let right = right as u32;
                let bottom = bottom as u32;
                (
                    left,
                    top,
                    right.saturating_sub(left),
                    bottom.saturating_sub(top),
                )
            } else {
                (0, 0, canvas.width(), canvas.height())
            };
            if screen_w == 0 || screen_h == 0 {
                return Ok(());
            }
            let mut screen =
                ScratchPixmap::take(screen_w, screen_h).ok_or_else(|| RenderError {
                    message: "cannot allocate a tiling pattern".to_string(),
                })?;
            {
                let mut screen_canvas = screen.as_mut();
                let mut tile_count = 0i64;
                for tile_y in first_y..=last_y {
                    for tile_x in first_x..=last_x {
                        if tile_count & 31 == 0 && render_cancelled() {
                            return Err(RenderError::cancelled());
                        }
                        tile_count += 1;
                        let (start_x, start_y) = tile_origin(
                            pattern_to_device,
                            left_offset,
                            top_offset,
                            tile_x,
                            tile_y,
                            pattern.x_step,
                            pattern.y_step,
                        );
                        screen_canvas.draw_pixmap(
                            start_x - screen_left as i32,
                            start_y - screen_top as i32,
                            cell.as_ref(),
                            &PixmapPaint {
                                quality: tiny_skia::FilterQuality::Nearest,
                                ..PixmapPaint::default()
                            },
                            Transform::identity(),
                            None,
                        );
                    }
                }
            }
            if render_cancelled() {
                return Err(RenderError::cancelled());
            }
            canvas.draw_pixmap(
                screen_left as i32,
                screen_top as i32,
                screen.as_ref(),
                &PixmapPaint {
                    opacity,
                    blend_mode: blend_mode(*blend),
                    ..PixmapPaint::default()
                },
                Transform::identity(),
                mask,
            );
        }
        DrawOp::Shading {
            bbox,
            shading,
            alpha,
            flip_y,
            blend,
        } => {
            if let ShadingKind::Sampled {
                clip: _,
                background: _,
                width,
                height,
                pixels,
                ..
            } = &shading.kind
            {
                let Some(pixmap) = PixmapRef::from_bytes(pixels.as_slice(), *width, *height) else {
                    return Ok(());
                };
                let left = bbox.left as f32 / 1_000_000.0;
                let right = bbox.right as f32 / 1_000_000.0;
                let top = bbox.top as f32 / 1_000_000.0;
                let bottom = bbox.bottom as f32 / 1_000_000.0;
                // Place through the current device transform, not the page
                // viewport: tiling cells and other sub-canvases pass a
                // translated transform while the viewport still describes
                // the page.
                let mut corner_a = tiny_skia::Point::from_xy(left, top);
                let mut corner_b = tiny_skia::Point::from_xy(right, bottom);
                transform.map_point(&mut corner_a);
                transform.map_point(&mut corner_b);
                let x0 = corner_a.x.min(corner_b.x);
                let x1 = corner_a.x.max(corner_b.x);
                let y0 = corner_a.y.min(corner_b.y);
                let y1 = corner_a.y.max(corner_b.y);
                let sx = (x1 - x0) / pixmap.width() as f32;
                let sy = (y1 - y0) / pixmap.height() as f32;
                let transform = if *flip_y {
                    Transform::from_row(sx, 0.0, 0.0, -sy, x0, y1)
                } else {
                    Transform::from_row(sx, 0.0, 0.0, sy, x0, y0)
                };
                canvas.draw_pixmap(
                    0,
                    0,
                    pixmap,
                    &PixmapPaint {
                        opacity: alpha.clamp(0.0, 1.0),
                        blend_mode: blend_mode(*blend),
                        quality: tiny_skia::FilterQuality::Bicubic,
                    },
                    transform,
                    mask,
                );
                return Ok(());
            }
            // Axial/radial shading follows the continuous model of
            // ISO 32000-1 8.7.4.5.3: every device pixel centre is mapped
            // back through the inverse shading matrix, projected onto the
            // axis (axial) or solved against the two radii (radial), and
            // the stop function is evaluated exactly.  pdfium instead uses
            // a 256-entry table at t = i/256 and integer pixel corners
            // (cpdf_rendershading.cpp Draw{Axial,Radial}Shading); with many
            // stops that approximation shifts and quantises the gradient.
            // The checked-in goldens and pdf.js agree with the pixel-centre
            // evaluation (gradient_many_stops).
            //
            // pdfium's final matrix (cpdf_rendershading.cpp:1062) =
            // mtMatrix * buffer.GetMatrix() where mtMatrix =
            // pattern_to_form * mtObj2Device and the buffer matrix carries
            // the SAME device transform mtObj2Device already contains 鈥?            // row-vector products, so the inverse chain the pixel walks is
            // buffer^-1 * device^-1 * ctm^-1 * parent^-1 * Matrix^-1: the
            // device transform applies TWICE.  The recorded shading matrix
            // here is Matrix*ctm (pattern -> page); the viewport rides in
            // `transform`, so on the page canvas the pdfium-faithful
            // inverse is matrix^-1 * transform^-1 * transform^-1 鈥?the
            // transform pre-concated twice.  Sub-canvases (tiling cells,
            // groups) render with their recorded matrix + one transform,
            // which is what matches pdfium's degenerate tiling-nested
            // shadings empirically.
            let shading_matrix = Transform::from_row(
                shading.matrix[0],
                shading.matrix[1],
                shading.matrix[2],
                shading.matrix[3],
                shading.matrix[4],
                shading.matrix[5],
            );
            // The recorded shading matrix maps shading space to page space;
            // the page -> device transform has to be applied on top of it.
            // Order matters: this tiny-skia's Transform::pre_concat applies
            // its argument *first* (path/src/transform.rs:231-240:
            // pre_concat(other) = concat(self, other), and concat(a, b) maps
            // through b before a), so pre_concat composed the viewport
            // *before* the shading matrix.  That is invisible while the
            // gradient runs along x, because the error lands in the y
            // translation, but it collapses any gradient with a vertical
            // component: pdfium's final matrix is
            // mtMatrix * buffer.GetMatrix() with mtMatrix =
            // pattern_to_form * mtObj2Device and a translation-only buffer
            // matrix (cpdf_rendershading.cpp:1062, cpdf_devicebuffer.cpp:26),
            // i.e. the viewport rides once and on the right.
            let full = shading_matrix.post_concat(transform);
            let inverse = match full.invert() {
                Some(inverse) => inverse,
                None => return Ok(()), // degenerate CTM paints nothing
            };
            let mut corners = [
                tiny_skia::Point::from_xy(
                    bbox.left as f32 / 1_000_000.0,
                    bbox.bottom as f32 / 1_000_000.0,
                ),
                tiny_skia::Point::from_xy(
                    bbox.right as f32 / 1_000_000.0,
                    bbox.bottom as f32 / 1_000_000.0,
                ),
                tiny_skia::Point::from_xy(
                    bbox.right as f32 / 1_000_000.0,
                    bbox.top as f32 / 1_000_000.0,
                ),
                tiny_skia::Point::from_xy(
                    bbox.left as f32 / 1_000_000.0,
                    bbox.top as f32 / 1_000_000.0,
                ),
            ];
            for point in &mut corners {
                transform.map_point(point);
            }
            let min_x = corners
                .iter()
                .fold(f32::INFINITY, |m, p| m.min(p.x))
                .floor()
                .max(0.0) as i32;
            let min_y = corners
                .iter()
                .fold(f32::INFINITY, |m, p| m.min(p.y))
                .floor()
                .max(0.0) as i32;
            let max_x = corners
                .iter()
                .fold(f32::NEG_INFINITY, |m, p| m.max(p.x))
                .ceil()
                .min(canvas.width() as f32) as i32;
            let max_y = corners
                .iter()
                .fold(f32::NEG_INFINITY, |m, p| m.max(p.y))
                .ceil()
                .min(canvas.height() as f32) as i32;
            let width = (max_x - min_x).max(0) as u32;
            let height = (max_y - min_y).max(0) as u32;
            let Some(mut pixels) = ScratchPixmap::take(width, height) else {
                return Ok(());
            };

            // Shading coordinates arrive in micro-points.
            let to_points = |v: f32| f64::from(v) / 1_000_000.0;
            let (axis_x0, axis_y0, axis_x1, axis_y1, radius0, radius1) = match &shading.kind {
                ShadingKind::Axial { start, end } => (
                    to_points(start[0]),
                    to_points(start[1]),
                    to_points(end[0]),
                    to_points(end[1]),
                    0.0,
                    0.0,
                ),
                ShadingKind::Radial {
                    start,
                    start_radius,
                    end,
                    end_radius,
                } => (
                    to_points(start[0]),
                    to_points(start[1]),
                    to_points(end[0]),
                    to_points(end[1]),
                    f64::from(*start_radius) / 1_000_000.0,
                    f64::from(*end_radius) / 1_000_000.0,
                ),
                ShadingKind::Sampled { .. } => return Ok(()),
            };
            let dx = axis_x1 - axis_x0;
            let dy = axis_y1 - axis_y0;
            let dr = radius1 - radius0;
            let axis_len_sq = dx * dx + dy * dy;
            let radial = matches!(&shading.kind, ShadingKind::Radial { .. });

            // The stop list is evaluated exactly for each pixel; alpha is
            // applied once here instead of per pixel.
            let stops = &shading.stops;
            let stop_at = |t: f64| -> Option<(f32, f32, f32, f32)> {
                let (lo, hi) = (stops.first()?, stops.last()?);
                let (position, color) = if t <= f64::from(lo.0) {
                    (lo.0, lo.1)
                } else if t >= f64::from(hi.0) {
                    (hi.0, hi.1)
                } else {
                    let mut low = 0usize;
                    let mut high = stops.len() - 1;
                    while high - low > 1 {
                        let mid = (low + high) / 2;
                        if f64::from(stops[mid].0) <= t {
                            low = mid;
                        } else {
                            high = mid;
                        }
                    }
                    let (p0, c0) = stops[low];
                    let (p1, c1) = stops[high];
                    let f = ((t - f64::from(p0)) / f64::from(p1 - p0)) as f32;
                    let mut out = [0.0f32; 4];
                    for (i, value) in out.iter_mut().enumerate() {
                        *value = c0[i] + (c1[i] - c0[i]) * f;
                    }
                    (t as f32, out)
                };
                let _ = position;
                Some((color[0], color[1], color[2], color[3]))
            };

            let mut row_pixels = pixels.pixels_mut();
            let stride = width as usize;
            let decreasing = dr < 0.0 && dx.hypot(dy) < -dr;
            for row in 0..height {
                if row & 15 == 0 && render_cancelled() {
                    return Err(RenderError::cancelled());
                }
                let py = min_y + row as i32;
                // pixels_mut() is the WHOLE pixmap slice; address the row.
                let row_pixels =
                    &mut row_pixels[row as usize * stride..(row as usize + 1) * stride];
                for col_start in (0..width).step_by(4096) {
                    if col_start != 0 && render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                    let col_end = (col_start + 4096).min(width);
                    for col in col_start..col_end {
                        let px = min_x + col as i32;
                        // Rasterisation samples the pixel centre; the shading
                        // function is continuous, so the corner convention only
                        // shifts the gradient by half a device pixel.
                        let mut point = tiny_skia::Point::from_xy(px as f32 + 0.5, py as f32 + 0.5);
                        inverse.map_point(&mut point);
                        let ux = f64::from(point.x);
                        let uy = f64::from(point.y);
                        let fx = ux - axis_x0;
                        let fy = uy - axis_y0;
                        // s out of range without extend leaves the pixel
                        // untouched (transparent over the prior content).
                        let write = |row_pixels: &mut [PremultipliedColorU8], t: f64| {
                            let Some((r, g, b, a)) = stop_at(t.clamp(0.0, 1.0)) else {
                                return;
                            };
                            let a = a * alpha.clamp(0.0, 1.0);
                            row_pixels[col as usize] = PremultipliedColorU8::from_rgba(
                                ((r * a) * 255.0).round() as u8,
                                ((g * a) * 255.0).round() as u8,
                                ((b * a) * 255.0).round() as u8,
                                (a * 255.0).round() as u8,
                            )
                            .unwrap_or(PremultipliedColorU8::TRANSPARENT);
                        };
                        if radial {
                            let b = -2.0 * (fx * dx + fy * dy + radius0 * dr);
                            let c = fx * fx + fy * fy - radius0 * radius0;
                            let a = axis_len_sq - dr * dr;
                            let s = if b.abs() < 1e-12 {
                                if a.abs() < 1e-12 {
                                    continue;
                                }
                                (-c / a).sqrt()
                            } else if a.abs() < 1e-12 {
                                -c / b
                            } else {
                                let b2_4ac = b * b - 4.0 * a * c;
                                if b2_4ac < 0.0 {
                                    continue;
                                }
                                let root = b2_4ac.sqrt();
                                let s1 = (-b - root) / (2.0 * a);
                                let s2 = (-b + root) / (2.0 * a);
                                let (s1, s2) = if a <= 0.0 { (s2, s1) } else { (s1, s2) };
                                if decreasing {
                                    if s1 >= 0.0 || shading.extend[0] {
                                        s1
                                    } else {
                                        s2
                                    }
                                } else if s2 <= 1.0 || shading.extend[1] {
                                    s2
                                } else {
                                    s1
                                }
                            };
                            if radius0 + s * dr < 0.0 {
                                continue;
                            }
                            if s < 0.0 && !shading.extend[0] {
                                continue;
                            }
                            if s > 1.0 && !shading.extend[1] {
                                continue;
                            }
                            write(row_pixels, s);
                        } else {
                            let scale = if axis_len_sq > 0.0 {
                                (fx * dx + fy * dy) / axis_len_sq
                            } else {
                                0.0
                            };
                            if scale < 0.0 {
                                if !shading.extend[0] {
                                    continue;
                                }
                                write(row_pixels, 0.0);
                            } else if scale > 1.0 {
                                if !shading.extend[1] {
                                    continue;
                                }
                                write(row_pixels, 1.0);
                            } else {
                                write(row_pixels, scale);
                            }
                        }
                        let _ = stride;
                    }
                }
            }

            canvas.draw_pixmap(
                min_x,
                min_y,
                pixels.as_ref(),
                &PixmapPaint {
                    opacity: 1.0,
                    blend_mode: blend_mode(*blend),
                    quality: tiny_skia::FilterQuality::Nearest,
                },
                Transform::identity(),
                mask,
            );
            return Ok(());
        }
        DrawOp::SoftMask {
            mask: mask_list,
            luminance,
            blend,
            transfer,
            backdrop,
            ops,
        } => {
            let paint = PixmapPaint {
                blend_mode: blend_mode(*blend),
                ..PixmapPaint::default()
            };
            let exempt = contains_exempt_image(ops);
            let pieces = exempt.then(|| split_soft_masked_ops(ops));
            let has_masked = !exempt
                || pieces.as_ref().is_some_and(|pieces| {
                    pieces
                        .iter()
                        .any(|piece| matches!(piece, SoftMaskPiece::Masked(_)))
                });
            let masked_region = if !has_masked {
                None
            } else if let Some(pieces) = &pieces {
                let mut union = Some((0, 0, 0, 0));
                for piece in pieces {
                    let SoftMaskPiece::Masked(run) = piece else {
                        continue;
                    };
                    let region =
                        ops_device_region(run, transform, canvas.width(), canvas.height(), clip);
                    match (union, region) {
                        (Some(previous), Some(region)) => {
                            union = Some(union_regions(previous, region));
                        }
                        _ => {
                            union = None;
                            break;
                        }
                    }
                }
                union
            } else {
                ops_device_region(ops, transform, canvas.width(), canvas.height(), clip)
            };
            let target = if !has_masked {
                None
            } else {
                let region = match masked_region {
                    Some(region) => bounded_layer_region(region, canvas.width(), canvas.height()),
                    None => (0, 0, canvas.width(), canvas.height()),
                };
                (region.2 > 0 && region.3 > 0).then_some(region)
            };
            let local = if let Some((x, y, width, height)) = target {
                let offset_transform = translate_region_transform(transform, (x, y, width, height));
                let mut mask_pixmap =
                    ScratchPixmap::take(width, height).ok_or_else(|| RenderError {
                        message: "cannot allocate a soft mask".to_string(),
                    })?;
                if *luminance {
                    // pdfium clears the luminosity mask bitmap to /BC before
                    // rendering the mask group; /BC defaults to opaque black
                    // (cpdf_renderstatus.cpp:1531-1536 and 1604-1638).  The
                    // content layer converts /BC through the mask group's /CS.
                    let color = backdrop
                        .map(|color| {
                            Color::from_rgba(
                                color[0].clamp(0.0, 1.0),
                                color[1].clamp(0.0, 1.0),
                                color[2].clamp(0.0, 1.0),
                                color[3].clamp(0.0, 1.0),
                            )
                            .unwrap_or(Color::BLACK)
                        })
                        .unwrap_or(Color::BLACK);
                    mask_pixmap.fill(color);
                }
                {
                    let mask_clip =
                        (x != 0 || y != 0 || width != canvas.width() || height != canvas.height())
                            .then_some(DeviceClip {
                                x: 0.0,
                                y: 0.0,
                                width: width as f32,
                                height: height as f32,
                            });
                    let mut mask_canvas = mask_pixmap.as_mut();
                    draw_ops_sub_canvas(
                        &mut mask_canvas,
                        mask_list.ops.as_slice(),
                        offset_transform,
                        viewport,
                        None,
                        mask_clip,
                    )?;
                }
                let mut local = if *luminance {
                    // Rec.601 luminance (pdfium FXRGB2GRAY, fx_dib.h:210), not
                    // the Rec.709 weights tiny-skia's luminance mask uses.
                    luminance_mask(mask_pixmap.as_ref()).ok_or_else(|| {
                        if render_cancelled() {
                            RenderError::cancelled()
                        } else {
                            RenderError {
                                message: "cannot build a soft mask".to_string(),
                            }
                        }
                    })?
                } else {
                    take_mask_from_alpha(mask_pixmap.as_ref()).ok_or_else(|| {
                        if render_cancelled() {
                            RenderError::cancelled()
                        } else {
                            RenderError {
                                message: "cannot build a soft mask".to_string(),
                            }
                        }
                    })?
                };
                if let Some(transfer) = transfer {
                    if !apply_mask_transfer(&mut local, transfer, || render_cancelled()) {
                        return Err(RenderError::cancelled());
                    }
                }
                if let Some(parent) = mask {
                    if !limit_mask_to_region(&mut local, parent, (x, y, width, height), || {
                        render_cancelled()
                    }) {
                        return Err(RenderError::cancelled());
                    }
                }
                Some(local)
            } else {
                None
            };
            // An image carrying its own /SMask discards the ExtGState soft
            // mask for that object while every other mark in the same masked
            // span still receives it (pdfium cpdf_renderstatus.cpp:681-688
            // drops the mask dictionary when the image has an /SMask key).
            // Render masked runs into their own buffer and paint the exempt
            // images straight through so z-order is preserved.  A clip is
            // split along the same boundaries so an exempt image keeps its
            // clip while its siblings keep the graphics-state mask.
            let draw_run = |canvas: &mut tiny_skia::PixmapMut<'_>,
                            run: &[DrawOp]|
             -> Result<(), RenderError> {
                let Some(region) = target else {
                    return Ok(());
                };
                let local = local.as_ref().expect("target implies a built mask").mask();
                let (x, y, width, height) = region;
                let offset_transform = translate_region_transform(transform, (x, y, width, height));
                let mut temp = ScratchPixmap::take(width, height).ok_or_else(|| RenderError {
                    message: "cannot allocate a soft-masked group".to_string(),
                })?;
                {
                    let mut temp_canvas = temp.as_mut();
                    draw_ops_sub_canvas(
                        &mut temp_canvas,
                        run,
                        offset_transform,
                        viewport,
                        None,
                        None,
                    )?;
                }
                composite_pixmap_region(
                    canvas,
                    temp.as_ref(),
                    (x, y, width, height),
                    &paint,
                    Some(local),
                    || render_cancelled(),
                )
                .map_err(layer_error)
            };
            if let Some(pieces) = pieces {
                for piece in pieces {
                    if render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                    match piece {
                        SoftMaskPiece::Masked(run) => draw_run(canvas, &run)?,
                        SoftMaskPiece::Exempt(op) => {
                            // The parent clip/nested mask still applies; only
                            // the graphics-state mask is discarded.
                            draw_op(canvas, &op, transform, viewport, mask, clip, root)?;
                        }
                    }
                }
            } else {
                draw_run(canvas, ops)?;
            }
        }
        DrawOp::Group {
            alpha,
            blend,
            isolated,
            knockout,
            gray,
            ops,
        } => {
            // A group's buffer only needs to cover the group's ink.  PGF
            // output repeats a tiny glyph form with a transparency group
            // thousands of times, and allocating/compositing a page-sized
            // pixmap per form made that quadratic; the child bbox keeps the
            // buffer proportional to what the group can actually paint.
            let region = group_device_bounds(ops, transform, canvas.width(), canvas.height(), clip);
            let (offset_x, offset_y, group_width, group_height, group_transform) = match region {
                Some((_, _, 0, 0)) => return Ok(()),
                Some((x, y, width, height)) => (
                    x,
                    y,
                    width,
                    height,
                    translate_region_transform(transform, (x, y, width, height)),
                ),
                None => (0, 0, canvas.width(), canvas.height(), transform),
            };
            let allocate = |what: &str| {
                ScratchPixmap::take(group_width, group_height).ok_or_else(|| RenderError {
                    message: format!("cannot allocate a {what}"),
                })
            };
            // A group's buffer starts empty; the blend mode in force at `Do`
            // is applied once, when the buffer is composited (pdfium
            // cpdf_renderstatus.cpp:786-804; pdf.js endGroup).  Only knockout
            // needs the initial backdrop: each of its elements composites
            // against it rather than against the running group result.
            let needs_backdrop = !*isolated && *knockout;
            let backdrop = if needs_backdrop {
                Some(
                    copy_canvas_region(
                        canvas,
                        offset_x,
                        offset_y,
                        group_width,
                        group_height,
                        || render_cancelled(),
                    )
                    .map_err(|error| match error {
                        LayerError::Cancelled => RenderError::cancelled(),
                        LayerError::Allocate => RenderError {
                            message: "cannot copy the group backdrop".to_string(),
                        },
                    })?,
                )
            } else {
                None
            };
            let mut content = allocate("transparency group")?;
            if *knockout && !*isolated {
                // Knockout: each element is composited against the group's
                // initial backdrop, then merged into the group with its own
                // coverage (pdfium cfx_agg_devicedriver.cpp:1507-1524,
                // 540-600; pdf.js #compositeKnockoutSurface).  Each child
                // reuses the same marks/element/coverage buffers: a group
                // with many elements otherwise allocated three group-sized
                // buffers per child.
                let backdrop = backdrop.as_ref().expect("allocated for knockout");
                let mut marks = allocate("knockout element")?;
                let mut element = allocate("knockout element")?;
                let mut coverage = ScratchMask::take_uncleared(group_width, group_height)
                    .ok_or_else(|| RenderError {
                        message: "cannot allocate a knockout coverage".to_string(),
                    })?;
                for child in ops {
                    if render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                    marks.as_mut().fill(Color::TRANSPARENT);
                    {
                        let mut marks_canvas = marks.as_mut();
                        // Coverage is the element's geometry, not its alpha:
                        // render the same mark at full alpha so a 50%
                        // element still knocks out the full shape (pdf.js
                        // #createKnockoutMaskCanvas, canvas.js:1578-1636).
                        let coverage_op = coverage_op(child);
                        draw_op(
                            &mut marks_canvas,
                            &coverage_op,
                            group_transform,
                            viewport,
                            None,
                            None,
                            false,
                        )?;
                    }
                    element.as_mut().data_mut().copy_from_slice(backdrop.data());
                    {
                        let mut element_canvas = element.as_mut();
                        draw_ops_sub_canvas(
                            &mut element_canvas,
                            std::slice::from_ref(child),
                            group_transform,
                            viewport,
                            None,
                            None,
                        )?;
                    }
                    let (pixels, _) = marks.as_ref().data().as_chunks::<4>();
                    for (destination, pixel) in coverage.data_mut().iter_mut().zip(pixels.iter()) {
                        *destination = pixel[3];
                    }
                    let mut content_canvas = content.as_mut();
                    content_canvas.draw_pixmap(
                        0,
                        0,
                        element.as_ref(),
                        &PixmapPaint::default(),
                        Transform::identity(),
                        Some(coverage.mask()),
                    );
                }
            } else {
                let mut content_canvas = content.as_mut();
                draw_ops_sub_canvas(
                    &mut content_canvas,
                    ops,
                    group_transform,
                    viewport,
                    None,
                    None,
                )?;
            }
            if *gray && !gray_premultiplied(&mut content) {
                return Err(RenderError::cancelled());
            }
            canvas.draw_pixmap(
                offset_x,
                offset_y,
                content.as_ref(),
                &PixmapPaint {
                    opacity: alpha.clamp(0.0, 1.0),
                    blend_mode: blend_mode(*blend),
                    ..PixmapPaint::default()
                },
                Transform::identity(),
                mask,
            );
        }
        DrawOp::CmykGroup {
            alpha,
            blend,
            cmy,
            k,
            icc,
            intent,
            bpc,
        } => {
            // Image samples inside the passes are converted into this group's
            // space; the scope restores the outer one on every exit.
            let _ink_scope = enter_ink_group(icc.as_ref());
            // The two ink passes cover the same geometry (they are the same
            // content with different colour encodings), so one bbox serves
            // both.
            let region = group_device_bounds(cmy, transform, canvas.width(), canvas.height(), clip);
            let (offset_x, offset_y, group_width, group_height, group_transform) = match region {
                Some((_, _, 0, 0)) => return Ok(()),
                Some((x, y, width, height)) => (
                    x,
                    y,
                    width,
                    height,
                    translate_region_transform(transform, (x, y, width, height)),
                ),
                None => (0, 0, canvas.width(), canvas.height(), transform),
            };
            let allocate = |what: &str| {
                ScratchPixmap::take(group_width, group_height).ok_or_else(|| RenderError {
                    message: format!("cannot allocate a {what}"),
                })
            };
            let mut cmy_pixmap = allocate("CMYK group pass")?;
            {
                let mut target = cmy_pixmap.as_mut();
                draw_ops_sub_canvas(&mut target, cmy, group_transform, viewport, None, None)?;
            }
            let mut k_pixmap = allocate("CMYK group pass")?;
            {
                let mut target = k_pixmap.as_mut();
                draw_ops_sub_canvas(&mut target, k, group_transform, viewport, None, None)?;
            }
            let mut content = allocate("CMYK group")?;
            if !combine_cmyk(
                &cmy_pixmap,
                &k_pixmap,
                icc.as_deref(),
                *intent,
                Bpc::from(*bpc),
                &mut content,
            ) {
                return Err(RenderError::cancelled());
            }
            canvas.draw_pixmap(
                offset_x,
                offset_y,
                content.as_ref(),
                &PixmapPaint {
                    opacity: alpha.clamp(0.0, 1.0),
                    blend_mode: blend_mode(*blend),
                    ..PixmapPaint::default()
                },
                Transform::identity(),
                mask,
            );
        }
        DrawOp::StencilMask {
            mask: stencil,
            matrix,
            bbox: _,
            alpha,
            blend,
            ops,
        } => {
            // An /ImageMask used as a fill-pattern tint: paint the pattern
            // marks, then multiply them by the stencil alpha (pdfium
            // cpdf_imagerenderer.cpp:330-390 DrawPatternImage; pdf.js
            // canvas.js:4080-4120 fills the mask canvas with the pattern
            // using source-in).
            let Some(stencil_pixmap) = decode_image_cached(stencil, None, 0, Bpc::Off) else {
                return Ok(());
            };
            let region =
                match ops_device_region(ops, transform, canvas.width(), canvas.height(), clip) {
                    Some(region) => bounded_layer_region(region, canvas.width(), canvas.height()),
                    None => (0, 0, canvas.width(), canvas.height()),
                };
            let (width, height) = (region.2, region.3);
            if width == 0 || height == 0 {
                return Ok(());
            }
            let offset_transform = translate_region_transform(transform, region);
            let mut pattern = ScratchPixmap::take(width, height).ok_or_else(|| RenderError {
                message: "cannot allocate a pattern stencil".to_string(),
            })?;
            {
                let mut pattern_canvas = pattern.as_mut();
                draw_ops_sub_canvas(
                    &mut pattern_canvas,
                    ops,
                    offset_transform,
                    viewport,
                    None,
                    None,
                )?;
            }
            let mut mask_pixmap =
                ScratchPixmap::take(width, height).ok_or_else(|| RenderError {
                    message: "cannot allocate a stencil mask".to_string(),
                })?;
            {
                let mut mask_canvas = mask_pixmap.as_mut();
                let image_transform = image_device_transform(
                    *matrix,
                    offset_transform,
                    stencil_pixmap.width(),
                    stencil_pixmap.height(),
                );
                mask_canvas.draw_pixmap(
                    0,
                    0,
                    stencil_pixmap.as_ref().as_ref(),
                    &PixmapPaint {
                        // A stencil is a one-bit mask: pdfium magnifies it
                        // by nearest sampling, so its edges stay hard.
                        quality: tiny_skia::FilterQuality::Nearest,
                        ..PixmapPaint::default()
                    },
                    image_transform,
                    None,
                );
            }
            let coverage = take_mask_from_alpha(mask_pixmap.as_ref()).ok_or_else(|| {
                if render_cancelled() {
                    RenderError::cancelled()
                } else {
                    RenderError {
                        message: "cannot allocate a stencil coverage".to_string(),
                    }
                }
            })?;
            composite_pixmap_region(
                canvas,
                pattern.as_ref(),
                region,
                &PixmapPaint {
                    opacity: alpha.clamp(0.0, 1.0),
                    blend_mode: blend_mode(*blend),
                    quality: tiny_skia::FilterQuality::Nearest,
                },
                Some(coverage.mask()),
                || render_cancelled(),
            )
            .map_err(layer_error)?;
        }
        DrawOp::Clip {
            bbox,
            segments,
            even_odd,
            stroke,
            ops,
        } => {
            // A clip mask is page-sized (tiny-skia requires Mask and Pixmap
            // to match), so the old path costs O(clips * page area): the
            // allocation, the zeroing and any parent/child combine each walk
            // the whole page.  A figure built from thousands of cell clips
            // spends almost all of its render time there.
            //
            // When the clip has one normal-blend paint under it (the common
            // `clip -> clip -> image` cell), the masked result is one
            // premultiplied layer, so rendering it into a pixmap sized to
            // the clip bounds and compositing that back with SourceOver is
            // exact: `(paint * mask) over backdrop` is the same either way.
            // The buffer then costs only the clip area.  An integral
            // rectangular clip needs no mask at all (pdfium clips it
            // without AA), and a rectangle covering the canvas is a no-op.
            let rect_clip = if stroke.is_none() {
                clip_device_rect(segments, *bbox, transform, canvas.width(), canvas.height())
            } else {
                None
            };
            let bounds_clip = if stroke.is_none() {
                clip_device_bounds(*bbox, transform, canvas.width(), canvas.height())
            } else {
                None
            };
            if let Some(rect) = bounds_clip {
                let rule = if *even_odd {
                    FillRule::EvenOdd
                } else {
                    FillRule::Winding
                };
                let left = rect.left().round() as i32;
                let top = rect.top().round() as i32;
                let rect_w = (rect.width().round() as u32).min(canvas.width());
                let rect_h = (rect.height().round() as u32).min(canvas.height());
                if rect_w > 0 && rect_h > 0 {
                    let covers = left == 0
                        && top == 0
                        && rect_w == canvas.width()
                        && rect_h == canvas.height();
                    if mask.is_none() && covers && rect_clip.is_some() {
                        draw_ops_culled(canvas, ops, transform, viewport, None, clip, root)?;
                        return Ok(());
                    }
                    let area = u64::from(rect_w) * u64::from(rect_h);
                    let canvas_area = u64::from(canvas.width()) * u64::from(canvas.height());
                    let affordable = area.saturating_mul(4) <= canvas_area
                        && area.saturating_mul(4) <= 16 * 1024 * 1024;
                    let single = single_normal_leaf(ops);
                    if mask.is_none() && single && affordable {
                        let Some((mut cropped, mut cropped_mask)) =
                            take_clip_buffers(rect_w, rect_h)
                        else {
                            if render_cancelled() {
                                return Err(RenderError::cancelled());
                            }
                            return Err(RenderError {
                                message: "cannot allocate a cropped clip".to_string(),
                            });
                        };
                        let offset = Transform::from_row(
                            transform.sx,
                            transform.ky,
                            transform.kx,
                            transform.sy,
                            transform.tx - left as f32,
                            transform.ty - top as f32,
                        );
                        let region = Some(DeviceClip {
                            x: 0.0,
                            y: 0.0,
                            width: rect_w as f32,
                            height: rect_h as f32,
                        });
                        let draw_result = match rect_clip {
                            Some(_) => draw_ops_culled(
                                &mut cropped.as_mut(),
                                ops,
                                offset,
                                viewport,
                                None,
                                region,
                                root,
                            ),
                            None => {
                                let area = u64::from(rect_w) * u64::from(rect_h);
                                let mask_key = if area <= CLIP_MASK_CACHE_MAX_MASK as u64 {
                                    Some(
                                        match clip_mask_key(
                                            segments, *bbox, *even_odd, offset, rect_w, rect_h,
                                        ) {
                                            Some(key) => key,
                                            None => return Err(RenderError::cancelled()),
                                        },
                                    )
                                } else {
                                    None
                                };
                                let shared = mask_key.and_then(|key| {
                                    clip_mask_cache_get(&key).map(|mask| (key, mask))
                                });
                                let mask_ref: &Mask = match shared.as_ref() {
                                    Some((_, mask)) => mask.as_ref(),
                                    None => {
                                        let clip_path = clip_path_from(segments, *bbox);
                                        mask_fill_path_with_aa(
                                            &mut cropped_mask,
                                            &clip_path,
                                            rule,
                                            true,
                                            offset,
                                        );
                                        if let Some(key) = mask_key {
                                            clip_mask_cache_insert(key, &cropped_mask);
                                        }
                                        &cropped_mask
                                    }
                                };
                                draw_ops_culled(
                                    &mut cropped.as_mut(),
                                    ops,
                                    offset,
                                    viewport,
                                    Some(mask_ref),
                                    region,
                                    root,
                                )
                            }
                        };
                        if draw_result.is_ok() {
                            if rect_clip.is_some() && pixmap_is_opaque(cropped.as_ref()) {
                                blit_opaque_pixmap(canvas, cropped.as_ref(), left, top);
                            } else if u64::from(rect_w) * u64::from(rect_h) <= 256 {
                                if !blit_pixmap_source_over(canvas, cropped.as_ref(), left, top)
                                    && render_cancelled()
                                {
                                    return Err(RenderError::cancelled());
                                }
                            } else {
                                canvas.draw_pixmap(
                                    left,
                                    top,
                                    cropped.as_ref(),
                                    &PixmapPaint {
                                        opacity: 1.0,
                                        blend_mode: tiny_skia::BlendMode::SourceOver,
                                        quality: tiny_skia::FilterQuality::Nearest,
                                    },
                                    Transform::identity(),
                                    None,
                                );
                            }
                        }
                        let pixmap_data = cropped.take();
                        let mask_data = cropped_mask.take();
                        return_clip_buffers(pixmap_data, mask_data);
                        draw_result?;
                        return Ok(());
                    }
                }
            }
            let cropped_region = if let Some(clip_stroke) = stroke {
                stroke_clip_device_region(
                    *bbox,
                    clip_stroke,
                    transform,
                    canvas.width(),
                    canvas.height(),
                    clip,
                )
                .map(|region| bounded_layer_region(region, canvas.width(), canvas.height()))
            } else {
                bbox_device_region(*bbox, transform, canvas.width(), canvas.height(), clip)
                    .map(|region| bounded_layer_region(region, canvas.width(), canvas.height()))
            };
            if let Some(region) = cropped_region {
                let (x, y, width, height) = region;
                if width == 0 || height == 0 {
                    return Ok(());
                }
                let full = x == 0 && y == 0 && width == canvas.width() && height == canvas.height();
                if !full {
                    let offset_transform = translate_region_transform(transform, region);
                    let rule = if *even_odd {
                        FillRule::EvenOdd
                    } else {
                        FillRule::Winding
                    };
                    let rect_clip = if stroke.is_none() {
                        clip_device_rect(
                            segments,
                            *bbox,
                            transform,
                            canvas.width(),
                            canvas.height(),
                        )
                    } else {
                        None
                    };
                    let mut scratch: Option<ScratchMask> = None;
                    let cropped_mask = if rect_clip.is_some() {
                        match mask {
                            Some(parent) => {
                                match crop_mask_region(parent, region, || render_cancelled()) {
                                    Some(masked) => Some(masked),
                                    None => {
                                        return Err(if render_cancelled() {
                                            RenderError::cancelled()
                                        } else {
                                            RenderError {
                                                message: "cannot allocate a cropped clip mask"
                                                    .to_string(),
                                            }
                                        });
                                    }
                                }
                            }
                            None => None,
                        }
                    } else if let Some(clip_stroke) = stroke {
                        let mut band = ScratchPixmap::take(width, height).ok_or_else(|| {
                            if render_cancelled() {
                                RenderError::cancelled()
                            } else {
                                RenderError {
                                    message: "cannot allocate a cropped stroke clip mask"
                                        .to_string(),
                                }
                            }
                        })?;
                        let mut paint = Paint::default();
                        paint.set_color(Color::WHITE);
                        paint.anti_alias = true;
                        let clip_path = clip_path_from(segments, *bbox);
                        let spec =
                            stroke_spec(clip_stroke.width, clip_stroke.style.as_deref(), viewport);
                        stroke_path_with_aa(
                            &mut band.as_mut(),
                            &clip_path,
                            &paint,
                            &spec,
                            offset_transform,
                            None,
                        );
                        let mut local =
                            ScratchMask::take_uncleared(width, height).ok_or_else(|| {
                                if render_cancelled() {
                                    RenderError::cancelled()
                                } else {
                                    RenderError {
                                        message: "cannot allocate a cropped clip mask".to_string(),
                                    }
                                }
                            })?;
                        for (destination, pixel) in local
                            .data_mut()
                            .iter_mut()
                            .zip(band.data().as_chunks::<4>().0)
                        {
                            *destination = pixel[3];
                        }
                        if let Some(parent) = mask {
                            if !limit_mask_to_region(&mut local, parent, region, || {
                                render_cancelled()
                            }) {
                                return Err(RenderError::cancelled());
                            }
                        }
                        scratch = Some(local);
                        None
                    } else {
                        let mut local = ScratchMask::take(width, height).ok_or_else(|| {
                            if render_cancelled() {
                                RenderError::cancelled()
                            } else {
                                RenderError {
                                    message: "cannot allocate a cropped clip mask".to_string(),
                                }
                            }
                        })?;
                        let clip_path = clip_path_from(segments, *bbox);
                        mask_fill_path_with_aa(
                            &mut local,
                            &clip_path,
                            rule,
                            true,
                            offset_transform,
                        );
                        if let Some(parent) = mask {
                            if !limit_mask_to_region(&mut local, parent, region, || {
                                render_cancelled()
                            }) {
                                return Err(RenderError::cancelled());
                            }
                        }
                        scratch = Some(local);
                        None
                    };
                    let mask_ref: Option<&Mask> = cropped_mask
                        .as_ref()
                        .map(ScratchMask::mask)
                        .or_else(|| scratch.as_ref().map(ScratchMask::mask));
                    let mut destination =
                        copy_canvas_region(canvas, x, y, width, height, || render_cancelled())
                            .map_err(layer_error)?;
                    let draw_result = draw_ops_culled(
                        &mut destination.as_mut(),
                        ops,
                        offset_transform,
                        viewport,
                        mask_ref,
                        Some(DeviceClip {
                            x: 0.0,
                            y: 0.0,
                            width: width as f32,
                            height: height as f32,
                        }),
                        root,
                    );
                    let copy_result = if draw_result.is_ok() {
                        copy_pixmap_into_canvas(
                            canvas,
                            destination.as_ref(),
                            x,
                            y,
                            width,
                            height,
                            || render_cancelled(),
                        )
                        .map_err(layer_error)
                    } else {
                        Ok(())
                    };
                    draw_result?;
                    copy_result?;
                    return Ok(());
                }
            }
            let rule = if *even_odd {
                FillRule::EvenOdd
            } else {
                FillRule::Winding
            };
            // pdfium collapses a rectangular clip to an integral device rect
            // with no anti-aliasing (`SetClip_Rect`, cfx_renderdevice.cpp);
            // any other path becomes an 8-bpp coverage mask.
            let device_rect = if stroke.is_none() {
                clip_device_rect(segments, *bbox, transform, canvas.width(), canvas.height())
            } else {
                None
            };
            let cache_key = if stroke.is_none()
                && device_rect.is_none()
                && u64::from(canvas.width()) * u64::from(canvas.height())
                    <= CLIP_MASK_CACHE_MAX_MASK as u64
            {
                Some(
                    match clip_mask_key(
                        segments,
                        *bbox,
                        *even_odd,
                        transform,
                        canvas.width(),
                        canvas.height(),
                    ) {
                        Some(key) => key,
                        None => return Err(RenderError::cancelled()),
                    },
                )
            } else {
                None
            };
            let cached = cache_key.and_then(|key| clip_mask_cache_get(&key));
            let mut local = if cached.is_none() {
                Some(
                    ScratchMask::take(canvas.width(), canvas.height()).ok_or_else(|| {
                        if render_cancelled() {
                            RenderError::cancelled()
                        } else {
                            RenderError {
                                message: "cannot allocate a clip mask".to_string(),
                            }
                        }
                    })?,
                )
            } else {
                None
            };
            if let Some(local) = local.as_mut() {
                if let Some(stroke) = stroke {
                    let clip_path = clip_path_from(segments, *bbox);
                    // A pattern used as a stroke colour is painted through the
                    // stroked path (`SetClip_PathStroke`, cpdf_renderstatus.cpp
                    // `ClipPattern`), so the clip is the stroke band rather than
                    // the filled path.
                    let mut band = ScratchPixmap::take(canvas.width(), canvas.height())
                        .ok_or_else(|| RenderError {
                            message: "cannot allocate a stroke clip mask".to_string(),
                        })?;
                    let mut paint = Paint::default();
                    paint.set_color(Color::WHITE);
                    paint.anti_alias = true;
                    let spec = stroke_spec(stroke.width, stroke.style.as_deref(), viewport);
                    stroke_path_with_aa(
                        &mut band.as_mut(),
                        &clip_path,
                        &paint,
                        &spec,
                        transform,
                        None,
                    );
                    for (destination, pixel) in local
                        .data_mut()
                        .iter_mut()
                        .zip(band.data().as_chunks::<4>().0)
                    {
                        *destination = pixel[3];
                    }
                } else if let Some(device_rect) = device_rect {
                    let mut builder = PathBuilder::new();
                    builder.move_to(device_rect.left(), device_rect.top());
                    builder.line_to(device_rect.right(), device_rect.top());
                    builder.line_to(device_rect.right(), device_rect.bottom());
                    builder.line_to(device_rect.left(), device_rect.bottom());
                    builder.close();
                    if let Some(path) = builder.finish() {
                        local.fill_path(&path, FillRule::Winding, false, Transform::identity());
                    }
                } else {
                    let clip_path = clip_path_from(segments, *bbox);
                    mask_fill_path_with_aa(local, &clip_path, rule, true, transform);
                    if let Some(key) = cache_key {
                        clip_mask_cache_insert(key, local.mask());
                    }
                }
            }
            if let (Some(parent), Some(local)) = (mask, local.as_mut()) {
                for (chunk_index, (local_chunk, parent_chunk)) in local
                    .data_mut()
                    .chunks_mut(65536)
                    .zip(parent.data().chunks(65536))
                    .enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                    for (dst, source) in local_chunk.iter_mut().zip(parent_chunk) {
                        *dst = (*dst).min(*source);
                    }
                }
            }
            let mut combined = if mask.is_some() && local.is_none() {
                let parent = mask.expect("checked");
                let source = cached
                    .as_deref()
                    .expect("clip mask is either cached or allocated");
                let mut combined = ScratchMask::take_uncleared(canvas.width(), canvas.height())
                    .ok_or_else(|| {
                        if render_cancelled() {
                            RenderError::cancelled()
                        } else {
                            RenderError {
                                message: "cannot allocate a clip mask".to_string(),
                            }
                        }
                    })?;
                for (chunk_index, ((dst_chunk, a_chunk), b_chunk)) in combined
                    .data_mut()
                    .chunks_mut(65536)
                    .zip(parent.data().chunks(65536))
                    .zip(source.data().chunks(65536))
                    .enumerate()
                {
                    if chunk_index != 0 && render_cancelled() {
                        return Err(RenderError::cancelled());
                    }
                    for ((dst, a), b) in dst_chunk.iter_mut().zip(a_chunk).zip(b_chunk) {
                        *dst = (*a).min(*b);
                    }
                }
                Some(combined)
            } else {
                None
            };
            let mask_for_draw: &Mask = if let Some(local) = local.as_ref() {
                local.mask()
            } else if let Some(combined) = combined.as_ref() {
                combined.mask()
            } else {
                cached
                    .as_deref()
                    .expect("clip mask is either cached or allocated")
            };
            let draw_result = draw_ops_culled(
                canvas,
                ops,
                transform,
                viewport,
                Some(mask_for_draw),
                clip,
                root,
            );
            draw_result?;
        }
    }
    Ok(())
}
