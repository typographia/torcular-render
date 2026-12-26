//! Soft-mask splitting, coverage ops, clipping and tiny-skia path construction.

use super::*;

/// One z-ordered piece of a soft-masked span.
pub(crate) enum SoftMaskPiece {
    /// Ops rendered together into one buffer, then multiplied by the
    /// graphics-state mask.
    Masked(Vec<DrawOp>),
    /// An image (possibly wrapped in clips) whose own `/SMask` suppresses
    /// the graphics-state mask.
    Exempt(Box<DrawOp>),
}

/// Split a soft-masked span into masked runs and exempt images, splitting
/// clip wrappers along the same boundaries so each piece keeps its clip.
/// Only called when [`contains_exempt_image`] is true.
pub(crate) fn split_soft_masked_ops(ops: &[DrawOp]) -> Vec<SoftMaskPiece> {
    fn flush(pieces: &mut Vec<SoftMaskPiece>, masked: &mut Vec<DrawOp>) {
        if !masked.is_empty() {
            pieces.push(SoftMaskPiece::Masked(std::mem::take(masked)));
        }
    }
    let mut pieces = Vec::new();
    let mut masked: Vec<DrawOp> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            break;
        }
        match op {
            DrawOp::Image { image, .. } if image.smask.is_some() => {
                flush(&mut pieces, &mut masked);
                pieces.push(SoftMaskPiece::Exempt(Box::new(op.clone())));
            }
            DrawOp::Clip {
                bbox,
                segments,
                even_odd,
                stroke,
                ops: children,
            } if contains_exempt_image(children) => {
                flush(&mut pieces, &mut masked);
                for piece in split_soft_masked_ops(children) {
                    let (exempt, child_ops) = match piece {
                        SoftMaskPiece::Masked(run) => (false, run),
                        SoftMaskPiece::Exempt(op) => (true, vec![*op]),
                    };
                    let clip = DrawOp::Clip {
                        bbox: *bbox,
                        segments: segments.clone(),
                        even_odd: *even_odd,
                        stroke: stroke.clone(),
                        ops: child_ops,
                    };
                    if exempt {
                        pieces.push(SoftMaskPiece::Exempt(Box::new(clip)));
                    } else {
                        pieces.push(SoftMaskPiece::Masked(vec![clip]));
                    }
                }
            }
            _ => masked.push(op.clone()),
        }
    }
    flush(&mut pieces, &mut masked);
    pieces
}

/// The same mark as `op` but with its constant alpha forced to 1, used as
/// the geometric coverage of a knockout element.  An invisible mark keeps
/// its zero alpha.
pub(crate) fn coverage_op(op: &DrawOp) -> DrawOp {
    let mut copy = op.clone();
    match &mut copy {
        DrawOp::Path {
            fill,
            stroke,
            blend,
            ..
        } => {
            for color in [fill.as_mut(), stroke.as_deref_mut()].into_iter().flatten() {
                if color[3] > 0.0 {
                    color[3] = 1.0;
                }
            }
            *blend = crate::BlendMode::Normal;
        }
        DrawOp::GlyphPath { fill, blend, .. } => {
            if let Some(color) = fill {
                if color[3] > 0.0 {
                    color[3] = 1.0;
                }
            }
            *blend = crate::BlendMode::Normal;
        }
        DrawOp::Image {
            alpha, tint, blend, ..
        } => {
            if *alpha > 0.0 {
                *alpha = 1.0;
            }
            if let Some(tint) = tint {
                if tint[3] > 0.0 {
                    tint[3] = 1.0;
                }
            }
            *blend = crate::BlendMode::Normal;
        }
        DrawOp::Shading { alpha, blend, .. } | DrawOp::TilingPattern { alpha, blend, .. } => {
            if *alpha > 0.0 {
                *alpha = 1.0;
            }
            *blend = crate::BlendMode::Normal;
        }
        DrawOp::Group { alpha, blend, .. } | DrawOp::CmykGroup { alpha, blend, .. } => {
            if *alpha > 0.0 {
                *alpha = 1.0;
            }
            *blend = crate::BlendMode::Normal;
        }
        DrawOp::Glyph { fill, blend, .. } => {
            if fill[3] > 0.0 {
                fill[3] = 1.0;
            }
            *blend = crate::BlendMode::Normal;
        }
        DrawOp::GlyphRun { .. } | DrawOp::SoftMask { .. } | DrawOp::Clip { .. } => {}
        DrawOp::StencilMask { alpha, blend, .. } => {
            if *alpha > 0.0 {
                *alpha = 1.0;
            }
            *blend = crate::BlendMode::Normal;
        }
    }
    copy
}

/// The transform from an image's pixel grid to device pixels: the image
/// unit square is mapped to the page by `matrix` and the page to the device
/// by the viewport `transform`.
pub(crate) fn image_device_transform(
    matrix: [f32; 6],
    transform: Transform,
    width: u32,
    height: u32,
) -> Transform {
    let page_from_unit = Transform::from_row(
        matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5],
    );
    let unit_from_pixel =
        Transform::from_row(1.0 / width as f32, 0.0, 0.0, -1.0 / height as f32, 0.0, 1.0);
    transform
        .pre_concat(page_from_unit)
        .pre_concat(unit_from_pixel)
}

/// The integral device rect a rectangular clip collapses to, or `None` when
/// the clip is a general path (which needs a coverage mask).
/// Whether a clipped subtree is exactly one normal-blend paint (possibly
/// behind further clips).  Then the clip's mask multiplies one premultiplied
/// layer, so `(paint * mask) over backdrop` equals rendering the paint into a
/// cropped buffer, masking it, and compositing that buffer back.
thread_local! {
    /// Reusable cropped-pixmap and clip-mask buffers for single-leaf clips.
    /// Figure-heavy pages run thousands of small clip->image cells; each one
    /// used to allocate and zero a fresh pair.  Buffers are returned after the
    /// cell is composited, keeping at most a few small pairs per thread.
    static CLIP_BUFFERS: RefCell<Vec<(Vec<u8>, Vec<u8>)>> = RefCell::new(Vec::new());
}

thread_local! {
    /// Reusable standalone clip masks for the general/nested clip path; the
    /// stacked clip recursion returns buffers in LIFO order.
    static MASK_SCRATCH: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn take_mask_scratch(width: u32, height: u32) -> Option<Mask> {
    let mut mask = take_mask_scratch_uncleared(width, height)?;
    mask.data_mut().fill(0);
    Some(mask)
}

pub(crate) fn take_mask_scratch_uncleared(width: u32, height: u32) -> Option<Mask> {
    let len = (width as usize).checked_mul(height as usize)?;
    let mut data = MASK_SCRATCH
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    data.resize(len, 0);
    let size = IntSize::from_wh(width, height)?;
    Mask::from_vec(data, size)
}

const MASK_SCRATCH_MAX_BUFFER: usize = 4 * 1024 * 1024;
const MASK_SCRATCH_MAX_RETAINED: usize = 16 * 1024 * 1024;
const MASK_SCRATCH_MAX_ENTRIES: usize = 8;

pub(crate) fn return_mask_scratch(mask: Mask) {
    let data = mask.take();
    if data.capacity() > MASK_SCRATCH_MAX_BUFFER {
        return;
    }
    MASK_SCRATCH.with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.len() >= MASK_SCRATCH_MAX_ENTRIES {
            return;
        }
        let retained: usize = pool.iter().map(Vec::capacity).sum();
        if retained.saturating_add(data.capacity()) > MASK_SCRATCH_MAX_RETAINED {
            return;
        }
        pool.push(data);
    });
}

/// RAII handle to a zeroed, pooled coverage mask.  Dropping it returns the
/// allocation to the thread's mask pool so reentrant clip/group paths can
/// take and return masks in LIFO order without leaking buffers on errors.
pub(crate) struct ScratchMask {
    mask: Option<Mask>,
}

impl ScratchMask {
    pub(crate) fn take(width: u32, height: u32) -> Option<Self> {
        Some(Self {
            mask: Some(take_mask_scratch(width, height)?),
        })
    }

    /// Takes a pooled mask without zeroing it.  The caller must overwrite
    /// every byte before the mask is drawn.
    pub(crate) fn take_uncleared(width: u32, height: u32) -> Option<Self> {
        Some(Self {
            mask: Some(take_mask_scratch_uncleared(width, height)?),
        })
    }

    pub(crate) fn mask(&self) -> &Mask {
        self.mask.as_ref().expect("scratch mask is live")
    }

    pub(crate) fn mask_mut(&mut self) -> &mut Mask {
        self.mask.as_mut().expect("scratch mask is live")
    }
}

impl std::ops::Deref for ScratchMask {
    type Target = Mask;

    fn deref(&self) -> &Mask {
        self.mask()
    }
}

impl std::ops::DerefMut for ScratchMask {
    fn deref_mut(&mut self) -> &mut Mask {
        self.mask_mut()
    }
}

impl Drop for ScratchMask {
    fn drop(&mut self) {
        if let Some(mask) = self.mask.take() {
            return_mask_scratch(mask);
        }
    }
}

/// Builds a pooled coverage mask from a pixmap's alpha channel, matching
/// `Mask::from_pixmap(..., MaskType::Alpha)` without allocating a fresh mask.
pub(crate) fn take_mask_from_alpha(pixmap: PixmapRef<'_>) -> Option<ScratchMask> {
    let mut mask = ScratchMask::take_uncleared(pixmap.width(), pixmap.height())?;
    let (pixels, _) = pixmap.data().as_chunks::<4>();
    for (destination, pixel) in mask.data_mut().iter_mut().zip(pixels.iter()) {
        *destination = pixel[3];
    }
    Some(mask)
}

thread_local! {
    /// Reusable zeroed RGBA buffers for single-operation scratch pixmaps
    /// (shadings, glyph rasters, tinted images, tiling cells and temporary
    /// layers).  Nested draws take and return buffers in LIFO order.
    static PIXMAP_SCRATCH: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

const PIXMAP_SCRATCH_MAX_BUFFER: usize = 16 * 1024 * 1024;
const PIXMAP_SCRATCH_MAX_RETAINED: usize = 24 * 1024 * 1024;
const PIXMAP_SCRATCH_MAX_ENTRIES: usize = 8;

/// RAII handle to a zeroed, pooled offscreen pixmap.  Dropping it returns
/// the allocation to the thread's scratch pool for the next draw.
pub(crate) struct ScratchPixmap {
    pixmap: Option<Pixmap>,
}

impl ScratchPixmap {
    pub(crate) fn take(width: u32, height: u32) -> Option<Self> {
        let mut pixmap = Self::take_uncleared(width, height)?;
        pixmap.data_mut().fill(0);
        Some(pixmap)
    }

    /// Takes a pooled buffer without clearing it.  The caller must overwrite
    /// every byte before the pixmap is drawn.
    pub(crate) fn take_uncleared(width: u32, height: u32) -> Option<Self> {
        let size = IntSize::from_wh(width, height)?;
        let len = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        let mut data = PIXMAP_SCRATCH
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_default();
        data.resize(len, 0);
        Some(Self {
            pixmap: Some(Pixmap::from_vec(data, size)?),
        })
    }

    pub(crate) fn pixmap(&self) -> &Pixmap {
        self.pixmap.as_ref().expect("scratch pixmap is live")
    }

    /// Consumes the handle and takes its pixmap out of the pool's ownership,
    /// for callers that need an owned `Pixmap`.
    #[cfg(test)]
    pub(crate) fn into_pixmap(mut self) -> Pixmap {
        self.pixmap.take().expect("scratch pixmap is live")
    }
}

impl std::ops::Deref for ScratchPixmap {
    type Target = Pixmap;

    fn deref(&self) -> &Pixmap {
        self.pixmap()
    }
}

impl std::ops::DerefMut for ScratchPixmap {
    fn deref_mut(&mut self) -> &mut Pixmap {
        self.pixmap.as_mut().expect("scratch pixmap is live")
    }
}

impl Drop for ScratchPixmap {
    fn drop(&mut self) {
        let Some(pixmap) = self.pixmap.take() else {
            return;
        };
        let data = pixmap.take();
        if data.capacity() > PIXMAP_SCRATCH_MAX_BUFFER {
            return;
        }
        PIXMAP_SCRATCH.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() >= PIXMAP_SCRATCH_MAX_ENTRIES {
                return;
            }
            let retained: usize = pool.iter().map(Vec::capacity).sum();
            if retained.saturating_add(data.capacity()) > PIXMAP_SCRATCH_MAX_RETAINED {
                return;
            }
            pool.push(data);
        });
    }
}

pub(crate) fn take_clip_buffers(width: u32, height: u32) -> Option<(Pixmap, Mask)> {
    let pixels = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    let mask_len = width as usize * height as usize;
    let (mut pixmap_data, mut mask_data) = CLIP_BUFFERS
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    pixmap_data.resize(pixels, 0);
    pixmap_data.fill(0);
    mask_data.resize(mask_len, 0);
    mask_data.fill(0);
    let size = IntSize::from_wh(width, height)?;
    let pixmap = Pixmap::from_vec(pixmap_data, size)?;
    let mask = Mask::from_vec(mask_data, size)?;
    Some((pixmap, mask))
}

pub(crate) fn return_clip_buffers(pixmap_data: Vec<u8>, mask_data: Vec<u8>) {
    if pixmap_data.len() > 1024 * 1024 {
        return;
    }
    CLIP_BUFFERS.with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.len() < 8 {
            pool.push((pixmap_data, mask_data));
        }
    });
}

pub(crate) fn single_normal_leaf(ops: &[DrawOp]) -> bool {
    fn leaves(ops: &[DrawOp]) -> Option<usize> {
        let mut count = 0usize;
        for (index, op) in ops.iter().enumerate() {
            if index & 1023 == 0 && render_cancelled() {
                return None;
            }
            let n = match op {
                // A path that is both filled and stroked paints twice, so a
                // single clip mask would land between the two layers instead
                // of before both; keep those on the Mask path.
                DrawOp::Path {
                    blend,
                    fill,
                    stroke,
                    ..
                } => {
                    if *blend != crate::BlendMode::Normal || (fill.is_some() && stroke.is_some()) {
                        return None;
                    }
                    1
                }
                DrawOp::Glyph { blend, .. }
                | DrawOp::GlyphRun { blend, .. }
                | DrawOp::GlyphPath { blend, .. }
                | DrawOp::Image { blend, .. }
                | DrawOp::Shading { blend, .. }
                | DrawOp::TilingPattern { blend, .. } => {
                    if *blend != crate::BlendMode::Normal {
                        return None;
                    }
                    1
                }
                DrawOp::Clip { ops, .. } => leaves(ops)?,
                DrawOp::Group { .. }
                | DrawOp::CmykGroup { .. }
                | DrawOp::SoftMask { .. }
                | DrawOp::StencilMask { .. } => return None,
            };
            count += n;
            if count > 1 {
                return None;
            }
        }
        Some(count)
    }
    leaves(ops) == Some(1)
}

pub(crate) fn clip_device_bounds(
    bbox: Rect,
    transform: Transform,
    width: u32,
    height: u32,
) -> Option<tiny_skia::Rect> {
    if bbox.width() <= 0 || bbox.height() <= 0 {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for point in [
        Point::new(bbox.left, bbox.bottom),
        Point::new(bbox.right, bbox.bottom),
        Point::new(bbox.right, bbox.top),
        Point::new(bbox.left, bbox.top),
    ] {
        let (x, y) = points(point);
        let mut mapped = tiny_skia::Point::from_xy(x, y);
        transform.map_point(&mut mapped);
        min_x = min_x.min(mapped.x);
        min_y = min_y.min(mapped.y);
        max_x = max_x.max(mapped.x);
        max_y = max_y.max(mapped.y);
    }
    let left = min_x.floor().max(0.0);
    let top = min_y.floor().max(0.0);
    let right = max_x.ceil().min(width as f32);
    let bottom = max_y.ceil().min(height as f32);
    if right <= left || bottom <= top {
        return None;
    }
    tiny_skia::Rect::from_ltrb(left, top, right, bottom)
}

pub(crate) fn clip_device_rect(
    segments: &crate::ClipPath,
    bbox: Rect,
    transform: Transform,
    width: u32,
    height: u32,
) -> Option<tiny_skia::Rect> {
    if !segments.is_empty() && !is_axis_aligned_rectangle(segments, bbox) {
        return None;
    }
    clip_device_bounds(bbox, transform, width, height)
}

/// pdfium fills a path that is a rectangle in device space by snapping it to
/// whole pixels instead of antialiasing its edges, whenever the path is
/// filled and not stroked: CFX_RenderDevice::DrawPath takes the branch at
/// cfx_renderdevice.cpp:656-716 when the render option rect_aa is false,
/// which is the default.  Each edge moves to the nearest integer while the
/// rect keeps ceil(width) x ceil(height) pixels, so an edge at x.375 covers
/// the whole of pixel x and an edge at x.625 does not.
pub(crate) fn snapped_fill_rect(
    segments: &[PathSegment],
    transform: Transform,
) -> Option<tiny_skia::Rect> {
    let device = |point: Point| {
        let mut mapped = tiny_skia::Point::from_xy(points(point).0, points(point).1);
        transform.map_point(&mut mapped);
        (mapped.x, mapped.y)
    };
    let mut corners = [(0.0f32, 0.0f32); 5];
    let mut corner_count = 0usize;
    let mut closed = false;
    for (index, segment) in segments.iter().enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            return None;
        }
        match segment {
            PathSegment::MoveTo(point) => {
                if corner_count != 0 || closed || corner_count >= corners.len() {
                    return None;
                }
                corners[corner_count] = device(*point);
                corner_count += 1;
            }
            PathSegment::LineTo(point) => {
                if corner_count == 0 || closed || corner_count >= corners.len() {
                    return None;
                }
                corners[corner_count] = device(*point);
                corner_count += 1;
            }
            PathSegment::CubicTo { .. } => return None,
            PathSegment::Close => {
                if closed || corner_count == 0 {
                    return None;
                }
                closed = true;
            }
        }
    }
    // An explicit closing line adds a fifth corner equal to the first.
    if corner_count == 5 && corners[4] == corners[0] {
        corner_count = 4;
    }
    if corner_count != 4 {
        return None;
    }
    for index in 0..4 {
        let (ax, ay) = corners[index];
        let (bx, by) = corners[(index + 1) % 4];
        if ax != bx && ay != by {
            return None;
        }
    }
    if corners[0] == corners[2] || corners[1] == corners[3] {
        return None;
    }
    let x0 = corners[0].0.min(corners[2].0);
    let x1 = corners[0].0.max(corners[2].0);
    let y0 = corners[0].1.min(corners[2].1);
    let y1 = corners[0].1.max(corners[2].1);
    if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
        return None;
    }
    let mut left = x0.floor();
    let mut right = x1.ceil();
    let mut top = y0.floor();
    let mut bottom = y1.ceil();
    // A rect thinner than a pixel keeps one whole pixel (pdfium widens the
    // outer rect when ceil() left it empty).
    let width = (x1 - x0).ceil().max(1.0);
    let height = (y1 - y0).ceil().max(1.0);
    if right - left < width {
        right = left + width;
    }
    if bottom - top < height {
        bottom = top + height;
    }
    // The outer rect is one pixel larger than the float size unless both
    // edges land on integers; drop the pixel from whichever edge has the
    // larger slack, i.e. round each edge to the nearest integer.
    if right - left >= width + 1.0 {
        if x0 - left > right - x1 {
            left += 1.0;
        } else {
            right -= 1.0;
        }
    }
    if bottom - top >= height + 1.0 {
        if y0 - top > bottom - y1 {
            top += 1.0;
        } else {
            bottom -= 1.0;
        }
    }
    if [left, top, right, bottom]
        .iter()
        .any(|value| !value.is_finite() || value.abs() > MAX_RASTER_COORD)
    {
        return None;
    }
    tiny_skia::Rect::from_ltrb(left, top, right, bottom)
}

/// Whether the path is a simple axis-aligned rectangle matching `bbox`.
pub(crate) fn is_axis_aligned_rectangle(segments: &crate::ClipPath, bbox: Rect) -> bool {
    let as_f32 = |value: i64| value as f32 / 1_000_000.0;
    let corners = [
        (as_f32(bbox.left), as_f32(bbox.bottom)),
        (as_f32(bbox.right), as_f32(bbox.bottom)),
        (as_f32(bbox.right), as_f32(bbox.top)),
        (as_f32(bbox.left), as_f32(bbox.top)),
    ];
    let mut seen = [false; 4];
    let mut count = 0;
    let mut previous: Option<crate::ClipPoint> = None;
    for (index, segment) in segments.iter().enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            return false;
        }
        match segment {
            PathSegment::MoveTo(point) => {
                if index != 0 || !mark_corner(point, &corners, &mut seen) {
                    return false;
                }
                count += 1;
                previous = Some(point);
            }
            PathSegment::LineTo(point) => {
                let Some(prev) = previous else {
                    return false;
                };
                if prev.x != point.x && prev.y != point.y {
                    return false;
                }
                if !mark_corner(point, &corners, &mut seen) {
                    return false;
                }
                count += 1;
                previous = Some(point);
            }
            PathSegment::CubicTo { .. } => return false,
            PathSegment::Close => {}
        }
    }
    count == 4 && seen.iter().all(|seen| *seen)
}

fn mark_corner(point: crate::ClipPoint, corners: &[(f32, f32); 4], seen: &mut [bool; 4]) -> bool {
    for (index, (x, y)) in corners.iter().enumerate() {
        if point.x == *x && point.y == *y {
            if seen[index] {
                return false;
            }
            seen[index] = true;
            return true;
        }
    }
    false
}

/// The largest coordinate handed to the rasteriser, in points.  A fuzzed
/// transform can paint a path whose coordinates are astronomically large;
/// such coordinates saturate the scan converter's fixed-point conversion
/// (tiny_skia edge builder, `fdot6_safe`) and break its invariants, and
/// nothing beyond +-1e6 points can land on a tile anyway 鈥?the visible
/// result of dropping the segment is a no-op, matching pdfium's skip of
/// degenerate geometry.
pub(crate) const MAX_RASTER_COORD: f32 = 1.0e6;

pub(crate) fn raster_safe(point: Point) -> bool {
    let (x, y) = points(point);
    x.is_finite() && y.is_finite() && x.abs() < MAX_RASTER_COORD && y.abs() < MAX_RASTER_COORD
}

pub(crate) fn build_path(segments: &[PathSegment]) -> Option<tiny_skia::Path> {
    if render_cancelled() {
        return None;
    }
    for (index, segment) in segments.iter().enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            return None;
        }
        let safe = match segment {
            PathSegment::MoveTo(point) | PathSegment::LineTo(point) => raster_safe(*point),
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => raster_safe(*control1) && raster_safe(*control2) && raster_safe(*to),
            PathSegment::Close => true,
        };
        if !safe {
            return None;
        }
    }
    let mut builder = PathBuilder::new();
    let mut any = false;
    for (index, segment) in segments.iter().enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            return None;
        }
        match segment {
            PathSegment::MoveTo(point) => {
                builder.move_to(points(*point).0, points(*point).1);
                any = true;
            }
            PathSegment::LineTo(point) => {
                builder.line_to(points(*point).0, points(*point).1);
                any = true;
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                builder.cubic_to(
                    points(*control1).0,
                    points(*control1).1,
                    points(*control2).0,
                    points(*control2).1,
                    points(*to).0,
                    points(*to).1,
                );
                any = true;
            }
            PathSegment::Close => builder.close(),
        }
    }
    if any {
        builder.finish()
    } else {
        None
    }
}

pub(crate) fn build_clip_path(segments: &crate::ClipPath) -> Option<tiny_skia::Path> {
    build_clip_path_iter(segments.iter())
}

pub(crate) fn build_clip_path_segments(
    segments: &[PathSegment<crate::ClipPoint>],
) -> Option<tiny_skia::Path> {
    build_clip_path_iter(segments.iter().copied())
}

pub(crate) fn build_clip_path_iter(
    segments: impl Iterator<Item = PathSegment<crate::ClipPoint>>,
) -> Option<tiny_skia::Path> {
    let safe = |point: crate::ClipPoint| {
        point.x.is_finite()
            && point.y.is_finite()
            && point.x.abs() < MAX_RASTER_COORD
            && point.y.abs() < MAX_RASTER_COORD
    };
    let mut builder = PathBuilder::new();
    let mut any = false;
    for (index, segment) in segments.enumerate() {
        if index & 1023 == 0 && render_cancelled() {
            return None;
        }
        match segment {
            PathSegment::MoveTo(point) => {
                if !safe(point) {
                    return None;
                }
                builder.move_to(point.x, point.y);
                any = true;
            }
            PathSegment::LineTo(point) => {
                if !safe(point) {
                    return None;
                }
                builder.line_to(point.x, point.y);
                any = true;
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                if !safe(control1) || !safe(control2) || !safe(to) {
                    return None;
                }
                builder.cubic_to(control1.x, control1.y, control2.x, control2.y, to.x, to.y);
                any = true;
            }
            PathSegment::Close => builder.close(),
        }
    }
    if any {
        builder.finish()
    } else {
        None
    }
}

pub(crate) fn clip_path_from(segments: &crate::ClipPath, bbox: Rect) -> tiny_skia::Path {
    if segments.is_empty() {
        rect_path(bbox)
    } else {
        build_clip_path(segments).unwrap_or_else(|| rect_path(bbox))
    }
}

pub(crate) fn rect_path(rect: Rect) -> tiny_skia::Path {
    let mut builder = PathBuilder::new();
    let (left, bottom) = points(Point::new(rect.left, rect.bottom));
    let (right, top) = points(Point::new(rect.right, rect.top));
    builder.move_to(left, bottom);
    builder.line_to(right, bottom);
    builder.line_to(right, top);
    builder.line_to(left, top);
    builder.close();
    builder.finish().unwrap_or_else(|| {
        // A zero-sized rect still needs a valid path for the fill call.
        let mut empty = PathBuilder::new();
        empty.move_to(0.0, 0.0);
        empty.line_to(0.0, 0.0);
        empty.finish().expect("a line path is valid")
    })
}

pub(crate) fn points(point: Point) -> (f32, f32) {
    (point.x as f32 / 1_000_000.0, point.y as f32 / 1_000_000.0)
}

pub(crate) fn color_from(rgba: [f32; 4]) -> Color {
    Color::from_rgba(rgba[0], rgba[1], rgba[2], rgba[3]).unwrap_or(Color::BLACK)
}
