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

/// Device-space rectangle `(x, y, width, height)` used to skip operations
/// that cannot touch a tile.
#[derive(Clone, Copy)]
pub(crate) struct DeviceClip {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
}

impl DeviceClip {
    fn intersects(&self, bbox: (f32, f32, f32, f32), margin: f32) -> bool {
        bbox.0 < self.x + self.width + margin
            && bbox.0 + bbox.2 > self.x - margin
            && bbox.1 < self.y + self.height + margin
            && bbox.1 + bbox.3 > self.y - margin
    }
}

/// Device-space bounds of a display-list bbox, or `None` when the bbox is
/// empty/degenerate (conservatively treated as visible).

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

pub(crate) fn device_bounds(bbox: Rect, transform: Transform) -> Option<(f32, f32, f32, f32)> {
    // Adversarial content can push a corner past i64 range
    // (right - left overflows the subtraction itself, fuzzer
    // crash-1203c1a3); saturate first, then the f32 conversion bounds
    // the rest.
    let width = bbox.right.saturating_sub(bbox.left);
    let height = bbox.top.saturating_sub(bbox.bottom);
    if width <= 0 || height <= 0 {
        return None;
    }
    let points = [
        (
            bbox.left as f32 / 1_000_000.0,
            bbox.bottom as f32 / 1_000_000.0,
        ),
        (
            bbox.left as f32 / 1_000_000.0,
            bbox.top as f32 / 1_000_000.0,
        ),
        (
            bbox.right as f32 / 1_000_000.0,
            bbox.bottom as f32 / 1_000_000.0,
        ),
        (
            bbox.right as f32 / 1_000_000.0,
            bbox.top as f32 / 1_000_000.0,
        ),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in points {
        let mut point = tiny_skia::Point::from_xy(x, y);
        transform.map_point(&mut point);
        min_x = min_x.min(point.x);
        min_y = min_y.min(point.y);
        max_x = max_x.max(point.x);
        max_y = max_y.max(point.y);
    }
    Some((min_x, min_y, max_x - min_x, max_y - min_y))
}

/// Extra device pixels a marking op can paint outside its path bbox.
/// Strokes extend by half the line width, and miter joins by up to the miter
/// limit; culling with a fixed small margin would clip thick strokes when a
/// tile edge runs near them.
pub(crate) fn cull_margin(op: &DrawOp, transform: Transform) -> f32 {
    match op {
        DrawOp::Path {
            stroke: Some(_),
            width,
            stroke_style,
            ..
        } => {
            let scale = transform
                .sx
                .abs()
                .max(transform.sy.abs())
                .max(transform.kx.abs())
                .max(transform.ky.abs());
            let miter = stroke_style
                .as_ref()
                .map_or(10.0, |style| style.miter_limit.clamp(1.0, 20.0));
            8.0 + width * scale * miter * 2.0
        }
        _ => 8.0,
    }
}

/// Device-space union of a group's child operations, clamped to the canvas.
///
/// `None` means "use the whole canvas": at least one child has no usable
/// bbox, so a sub-region would risk clipping it.  An empty rectangle means
/// the group paints nothing.
pub(crate) fn group_device_bounds(
    ops: &[DrawOp],
    transform: Transform,
    width: u32,
    height: u32,
) -> Option<(i32, i32, u32, u32)> {
    if ops.is_empty() {
        return Some((0, 0, 0, 0));
    }
    let mut left = f32::INFINITY;
    let mut top = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for op in ops {
        let bounds = device_bounds(op.bbox(), transform)?;
        let margin = cull_margin(op, transform);
        left = left.min(bounds.0 - margin);
        top = top.min(bounds.1 - margin);
        right = right.max(bounds.0 + bounds.2 + margin);
        bottom = bottom.max(bounds.1 + bounds.3 + margin);
    }
    let x0 = left.floor().max(0.0) as i64;
    let y0 = top.floor().max(0.0) as i64;
    let x1 = right.ceil().min(width as f32).max(0.0) as i64;
    let y1 = bottom.ceil().min(height as f32).max(0.0) as i64;
    if x1 <= x0 || y1 <= y0 {
        return Some((0, 0, 0, 0));
    }
    // A large group is cheaper to render in place than to copy out and back.
    if (x0 == 0 && y0 == 0 && x1 >= i64::from(width) && y1 >= i64::from(height))
        || (x1 - x0) as f64 * (y1 - y0) as f64 >= f64::from(width) * f64::from(height) * 0.9
    {
        return None;
    }
    Some((x0 as i32, y0 as i32, (x1 - x0) as u32, (y1 - y0) as u32))
}

/// Copies a device-space rectangle out of the page canvas.
pub(crate) fn copy_canvas_region(
    canvas: &tiny_skia::PixmapMut<'_>,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Option<tiny_skia::Pixmap> {
    let mut out = tiny_skia::Pixmap::new(width, height)?;
    {
        let mut out_canvas = out.as_mut();
        out_canvas.draw_pixmap(
            -x,
            -y,
            canvas.as_ref(),
            &tiny_skia::PixmapPaint::default(),
            Transform::identity(),
            None,
        );
    }
    Some(out)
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
) {
    for ((pixel, cmy_pixel), k_pixel) in out
        .data_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(cmy.data().as_chunks::<4>().0)
        .zip(k.data().as_chunks::<4>().0)
    {
        let alpha = cmy_pixel[3];
        if alpha == 0 {
            *pixel = [0, 0, 0, 0];
            continue;
        }
        // The tint the pass painted: un-premultiply, then complement back.
        let tint = |value: u8| {
            let straight =
                (u32::from(value) * 255 + u32::from(alpha) / 2) / u32::from(alpha);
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
        let premultiply = |value: u8| {
            ((u32::from(value) * u32::from(alpha) + 127) / 255) as u8
        };
        *pixel = [
            premultiply(rgb[0]),
            premultiply(rgb[1]),
            premultiply(rgb[2]),
            alpha,
        ];
    }
}

/// Converts a premultiplied buffer to grey in place, keeping its alpha.
///
/// A transparency group whose /CS is a one-component space blends in
/// DeviceGray (ISO 32000-1 11.4.7), so its contents reach the page without
/// colour.  The weights are Rec.709 luma, the ones the CSS grayscale filter
/// uses, which is what pdf.js applies to a finished group canvas
/// (canvas.js:3816-3845).  Luma is linear in the premultiplied channels, so
/// no un-premultiplication is needed.
pub(crate) fn gray_premultiplied(pixmap: &mut Pixmap) {
    for pixel in pixmap.data_mut().as_chunks_mut::<4>().0 {
        let gray = (0.2126 * f32::from(pixel[0])
            + 0.7152 * f32::from(pixel[1])
            + 0.0722 * f32::from(pixel[2])
            + 0.5) as u8;
        pixel[0] = gray;
        pixel[1] = gray;
        pixel[2] = gray;
    }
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
        let run = match &ops[index] {
            DrawOp::Path {
                glyph: Some(glyph), ..
            } => Some(glyph.run),
            _ => None,
        };
        if let Some(run) = run {
            let mut end = index + 1;
            while end < ops.len() {
                match &ops[end] {
                    DrawOp::Path {
                        glyph: Some(glyph), ..
                    } if glyph.run == run => end += 1,
                    _ => break,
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
                draw_glyph_run(canvas, &ops[index..end], transform, viewport, mask, clip, root)?;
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
    Ok(())
}

/// Device-pixel shifts for one run, following pdfium `AdjustGlyphSpace`
/// (cfx_renderdevice.cpp:52-92): every origin is rounded to the device grid,
/// then walking the run right-to-left, a glyph moves one pixel towards its
/// successor when the true spacing exceeds the snapped spacing by more than
/// half a pixel.  Runs that are not axis-aligned in device space are snapped
/// but not corrected.
pub(crate) fn glyph_run_shifts(
    glyphs: &[crate::GlyphSnap],
    transform: Transform,
    viewport: &Viewport,
) -> Vec<(f32, f32)> {
    let mut shifts = vec![(0.0, 0.0); glyphs.len()];
    if glyphs.is_empty() {
        return shifts;
    }
    // Text taller than 50 device units takes pdfium's outline path, which
    // does not snap the bitmap-glyph origin.
    if glyphs[0].size * viewport.scale > 50.0 {
        return shifts;
    }
    let device = glyphs
        .iter()
        .map(|glyph| {
            let mut point = tiny_skia::Point::from_xy(
                glyph.origin.x as f32 / 1_000_000.0,
                glyph.origin.y as f32 / 1_000_000.0,
            );
            transform.map_point(&mut point);
            point
        })
        .collect::<Vec<_>>();
    let mut snapped = device
        .iter()
        .map(|point| (point.x.round() as i32, point.y.round() as i32))
        .collect::<Vec<_>>();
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
                (device[i].y, device[i - 1].y)
            } else {
                (device[i].x, device[i - 1].x)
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
    for ((shift, snapped), device) in shifts.iter_mut().zip(snapped.iter()).zip(device.iter()) {
        // Relative to the unsnapped device origin, so the rasteriser moves
        // the path onto the snapped pixel and applies the correction.
        *shift = (snapped.0 as f32 - device.x, snapped.1 as f32 - device.y);
    }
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
    [
        device.sx as f64,
        xy_term,
        yx_term,
        -(device.sy as f64),
    ]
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
    let mut glyphs: Vec<crate::GlyphSnap> = Vec::new();
    for op in ops {
        if let DrawOp::Path {
            glyph: Some(glyph), ..
        } = op
        {
            if glyphs
                .last()
                .is_none_or(|last| last.origin != glyph.origin || last.advance != glyph.advance)
            {
                glyphs.push(*glyph);
            }
        }
    }
    let shifts = glyph_run_shifts(&glyphs, transform, viewport);
    for op in ops {
        let Some(glyph) = (match op {
            DrawOp::Path { glyph, .. } => glyph.as_ref(),
            _ => None,
        }) else {
            draw_op(canvas, op, transform, viewport, mask, clip, root)?;
            continue;
        };
        let index = glyphs
            .iter()
            .position(|candidate| {
                candidate.origin == glyph.origin && candidate.advance == glyph.advance
            })
            .unwrap_or(0);
        let (device_dx, device_dy) = shifts[index];
        if device_dx.abs() < 1e-4 && device_dy.abs() < 1e-4 {
            draw_op(canvas, op, transform, viewport, mask, clip, root)?;
            continue;
        }
        let (page_dx, page_dy) = page_delta(transform, device_dx, device_dy);
        let mut shifted = op.clone();
        if let DrawOp::Path { segments, .. } = &mut shifted {
            translate_segments(segments, page_dx, page_dy);
        }
        draw_op(canvas, &shifted, transform, viewport, mask, clip, root)?;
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
pub(crate) fn draw_op(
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
                let bitmap = torcular_freetype::glyph_bitmap_mm(
                    face.as_slice(),
                    *face_index,
                    *gid,
                    glyph_bitmap_matrix(device, viewport.rotate % 180 == 90),
                    *hinted,
                    true,
                    mm,
                );
                if let Some(bitmap) = bitmap {
                    // pdfium renders the glyph as an LCD bitmap and, when
                    // `normalize` is set (its display default), averages the
                    // three subpixel channels before the gamma blend.
                    let w = bitmap.width / 3;
                    let h = bitmap.rows;
                    if w > 0 && h > 0 {
                        if let Some(size) = tiny_skia::IntSize::from_wh(w, h) {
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
                            let mut data = vec![0u8; w as usize * h as usize * 4];
                            let fill_alpha = (fill[3].clamp(0.0, 1.0) * 255.0).round() as u16;
                            for row in 0..h as usize {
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
                                        / 255) as f32;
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
                            if let Some(pixmap) = tiny_skia::Pixmap::from_vec(data, size) {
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
                }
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
                paint.set_color(color_from(*color));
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
                        None => {
                            stroke_path_with_aa(canvas, &path, &paint, &spec, transform, mask)
                        }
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
            if let Some(base) = decode_image_cached(image, *ink, *intent, Bpc::from(*bpc)) {
                let tinted = tint.as_ref().map(|tint| {
                    let mut pixmap = (*base).clone();
                    let red = (tint[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let green = (tint[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let blue = (tint[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let tint_alpha = tint[3].clamp(0.0, 1.0);
                    for pixel in pixmap.data_mut().as_chunks_mut::<4>().0 {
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
                    pixmap
                });
                let pixmap: &Pixmap = tinted.as_ref().unwrap_or_else(|| base.as_ref());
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
                    let max_x = corners.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
                    let min_y = corners.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
                    let max_y = corners.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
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
                    if let Some(layer) = masked_layer(canvas, pixmap.as_ref(), image, image_transform) {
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
                let dest_left = x0.floor();
                let dest_top = y0.floor();
                let dest_w = (x1.ceil() - dest_left).max(1.0) as u32;
                let dest_h = (y1.ceil() - dest_top).max(1.0) as u32;
                // CStretchEngine::Start (cstretchengine.cpp:310) force-enables
                // bilinear by geometry: dest_height / 8 < src_w * src_h /
                // dest_width (integer divisions).  It only matters on the
                // magnify axis 鈥?a minify axis keeps the area filter.
                let interpolate = image.interpolate
                    || pdfium_forces_bilinear(
                        dest_w,
                        dest_h,
                        image.width,
                        image.height,
                    );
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
                let pixmap = match apply_source_smask(pixmap, image) {
                    Some(masked) => {
                        masked_source = masked;
                        masked_source.as_ref()
                    }
                    None => pixmap.as_ref(),
                };
                let stretched;
                let (pixmap, image_transform) =
                    match pdfium_stretch(pixmap, dest_w, dest_h, interpolate) {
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
            let Some(mut cell) = Pixmap::new(cell_w, cell_h) else {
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
                for pixel in cell.data_mut().as_chunks_mut::<4>().0 {
                    let coverage = u32::from(pixel[3]);
                    let out_alpha = coverage * tint_alpha / 255;
                    pixel[0] = (red * out_alpha / 255) as u8;
                    pixel[1] = (green * out_alpha / 255) as u8;
                    pixel[2] = (blue * out_alpha / 255) as u8;
                    pixel[3] = out_alpha as u8;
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
            let mut screen =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a tiling pattern".to_string(),
                })?;
            {
                let mut screen_canvas = screen.as_mut();
                for tile_y in first_y..=last_y {
                    for tile_x in first_x..=last_x {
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
                            start_x,
                            start_y,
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
            canvas.draw_pixmap(
                0,
                0,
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
                let Some(size) = IntSize::from_wh(*width, *height) else {
                    return Ok(());
                };
                let Some(pixmap) = Pixmap::from_vec((**pixels).clone(), size) else {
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
                    pixmap.as_ref(),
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
            let Some(mut pixels) = Pixmap::new(width, height) else {
                return Ok(());
            };

            // Shading coordinates arrive in micro-points.
            let to_points = |v: f32| f64::from(v) / 1_000_000.0;
            let (axis_x0, axis_y0, axis_x1, axis_y1, radius0, radius1) =
                match &shading.kind {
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
                let py = min_y + row as i32;
                // pixels_mut() is the WHOLE pixmap slice; address the row.
                let row_pixels =
                    &mut row_pixels[row as usize * stride..(row as usize + 1) * stride];
                for col in 0..width {
                    let px = min_x + col as i32;
                    // Rasterisation samples the pixel centre; the shading
                    // function is continuous, so the corner convention only
                    // shifts the gradient by half a device pixel.
                    let mut point =
                        tiny_skia::Point::from_xy(px as f32 + 0.5, py as f32 + 0.5);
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
                        row_pixels[col as usize] =
                            PremultipliedColorU8::from_rgba(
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
            let mut mask_pixmap =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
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
                let mut mask_canvas = mask_pixmap.as_mut();
                draw_ops_sub_canvas(
                    &mut mask_canvas,
                    mask_list.ops.as_slice(),
                    transform,
                    viewport,
                    None,
                    None,
                )?;
            }
            let mut local = if *luminance {
                // Rec.601 luminance (pdfium FXRGB2GRAY, fx_dib.h:210), not
                // the Rec.709 weights tiny-skia's luminance mask uses.
                luminance_mask(mask_pixmap.as_ref()).ok_or_else(|| RenderError {
                    message: "cannot build a soft mask".to_string(),
                })?
            } else {
                Mask::from_pixmap(mask_pixmap.as_ref(), tiny_skia::MaskType::Alpha)
            };
            if let Some(transfer) = transfer {
                for value in local.data_mut() {
                    *value = transfer[*value as usize];
                }
            }
            if let Some(parent) = mask {
                for (dst, value) in local.data_mut().iter_mut().zip(parent.data()) {
                    *dst = (*dst).min(*value);
                }
            }
            // An image carrying its own /SMask discards the ExtGState soft
            // mask for that object while every other mark in the same masked
            // span still receives it (pdfium cpdf_renderstatus.cpp:681-688
            // drops the mask dictionary when the image has an /SMask key).
            // Render masked runs into their own buffer and paint the exempt
            // images straight through so z-order is preserved.  A clip is
            // split along the same boundaries so an exempt image keeps its
            // clip while its siblings keep the graphics-state mask.
            let width = canvas.width();
            let height = canvas.height();
            let allocate_temp = || {
                Pixmap::new(width, height).ok_or_else(|| RenderError {
                    message: "cannot allocate a soft-masked group".to_string(),
                })
            };
            if contains_exempt_image(ops) {
                for piece in split_soft_masked_ops(ops) {
                    match piece {
                        SoftMaskPiece::Masked(run) => {
                            let mut temp = allocate_temp()?;
                            {
                                let mut temp_canvas = temp.as_mut();
                                draw_ops_sub_canvas(&mut temp_canvas, &run, transform, viewport, None, None)?;
                            }
                            canvas.draw_pixmap(
                                0,
                                0,
                                temp.as_ref(),
                                &paint,
                                Transform::identity(),
                                Some(&local),
                            );
                        }
                        SoftMaskPiece::Exempt(op) => {
                            // The parent clip/nested mask still applies; only
                            // the graphics-state mask is discarded.
                            draw_op(canvas, &op, transform, viewport, mask, clip, root)?;
                        }
                    }
                }
            } else {
                let mut temp = allocate_temp()?;
                {
                    let mut temp_canvas = temp.as_mut();
                    draw_ops_sub_canvas(&mut temp_canvas, ops, transform, viewport, None, None)?;
                }
                canvas.draw_pixmap(
                    0,
                    0,
                    temp.as_ref(),
                    &paint,
                    Transform::identity(),
                    Some(&local),
                );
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
            let region = group_device_bounds(ops, transform, canvas.width(), canvas.height());
            let (offset_x, offset_y, group_width, group_height, group_transform) = match region {
                Some((_, _, 0, 0)) => return Ok(()),
                Some((x, y, width, height)) => (
                    x,
                    y,
                    width,
                    height,
                    transform.post_translate(-x as f32, -y as f32),
                ),
                None => (0, 0, canvas.width(), canvas.height(), transform),
            };
            let allocate = |what: &str| {
                Pixmap::new(group_width, group_height).ok_or_else(|| RenderError {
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
                if offset_x == 0
                    && offset_y == 0
                    && group_width == canvas.width()
                    && group_height == canvas.height()
                {
                    Some(canvas.as_ref().to_owned())
                } else {
                    Some(copy_canvas_region(
                        canvas,
                        offset_x,
                        offset_y,
                        group_width,
                        group_height,
                    ).ok_or_else(|| RenderError {
                        message: "cannot copy the group backdrop".to_string(),
                    })?)
                }
            } else {
                None
            };
            let mut content = allocate("transparency group")?;
            if *knockout && !*isolated {
                // Knockout: each element is composited against the group's
                // initial backdrop, then merged into the group with its own
                // coverage (pdfium cfx_agg_devicedriver.cpp:1507-1524,
                // 540-600; pdf.js #compositeKnockoutSurface).
                let backdrop = backdrop.as_ref().expect("allocated for knockout");
                for child in ops {
                    let mut marks = allocate("knockout element")?;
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
                    let mut element = backdrop.as_ref().to_owned();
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
                    let coverage = Mask::from_pixmap(marks.as_ref(), tiny_skia::MaskType::Alpha);
                    let mut content_canvas = content.as_mut();
                    content_canvas.draw_pixmap(
                        0,
                        0,
                        element.as_ref(),
                        &PixmapPaint::default(),
                        Transform::identity(),
                        Some(&coverage),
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
            if *gray {
                gray_premultiplied(&mut content);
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
            let region = group_device_bounds(cmy, transform, canvas.width(), canvas.height());
            let (offset_x, offset_y, group_width, group_height, group_transform) = match region {
                Some((_, _, 0, 0)) => return Ok(()),
                Some((x, y, width, height)) => (
                    x,
                    y,
                    width,
                    height,
                    transform.post_translate(-x as f32, -y as f32),
                ),
                None => (0, 0, canvas.width(), canvas.height(), transform),
            };
            let allocate = |what: &str| {
                Pixmap::new(group_width, group_height).ok_or_else(|| RenderError {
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
            combine_cmyk(
                &cmy_pixmap,
                &k_pixmap,
                icc.as_deref(),
                *intent,
                Bpc::from(*bpc),
                &mut content,
            );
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
            let mut pattern =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a pattern stencil".to_string(),
                })?;
            {
                let mut pattern_canvas = pattern.as_mut();
                draw_ops_sub_canvas(&mut pattern_canvas, ops, transform, viewport, None, None)?;
            }
            let mut mask_pixmap =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a stencil mask".to_string(),
                })?;
            {
                let mut mask_canvas = mask_pixmap.as_mut();
                let image_transform = image_device_transform(
                    *matrix,
                    transform,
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
            let coverage = Mask::from_pixmap(mask_pixmap.as_ref(), tiny_skia::MaskType::Alpha);
            canvas.draw_pixmap(
                0,
                0,
                pattern.as_ref(),
                &PixmapPaint {
                    opacity: alpha.clamp(0.0, 1.0),
                    blend_mode: blend_mode(*blend),
                    quality: tiny_skia::FilterQuality::Nearest,
                },
                Transform::identity(),
                Some(&coverage),
            );
        }
        DrawOp::Clip {
            bbox,
            segments,
            even_odd,
            stroke,
            ops,
        } => {
            // Build a device mask from the exact clip path, or its bbox when
            // the content supplied no segments.
            let clip_path = if segments.is_empty() {
                rect_path(*bbox)
            } else {
                build_path(segments).unwrap_or_else(|| rect_path(*bbox))
            };
            let mut local =
                Mask::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a clip mask".to_string(),
                })?;
            let rule = if *even_odd {
                FillRule::EvenOdd
            } else {
                FillRule::Winding
            };
            // pdfium collapses a rectangular clip to an integral device rect
            // with no anti-aliasing (`SetClip_Rect`, cfx_renderdevice.cpp);
            // any other path becomes an 8-bpp coverage mask.
            if let Some(stroke) = stroke {
                // A pattern used as a stroke colour is painted through the
                // stroked path (`SetClip_PathStroke`, cpdf_renderstatus.cpp
                // `ClipPattern`), so the clip is the stroke band rather than
                // the filled path.
                let mut band =
                    Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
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
                local = Mask::from_pixmap(band.as_ref(), tiny_skia::MaskType::Alpha);
            } else if let Some(device_rect) =
                clip_device_rect(segments, *bbox, transform, canvas.width(), canvas.height())
            {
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
                mask_fill_path_with_aa(&mut local, &clip_path, rule, true, transform);
            }
            let combined = match mask {
                Some(parent) => {
                    let mut combined =
                        Mask::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                            message: "cannot allocate a clip mask".to_string(),
                        })?;
                    for ((dst, a), b) in combined
                        .data_mut()
                        .iter_mut()
                        .zip(parent.data())
                        .zip(local.data())
                    {
                        *dst = (*a).min(*b);
                    }
                    combined
                }
                None => local,
            };
            draw_ops_culled(
                canvas,
                ops,
                transform,
                viewport,
                Some(&combined),
                clip,
                root,
            )?;
        }
    }
    Ok(())
}
