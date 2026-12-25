//! Device-space layer bounds, region copies and exact cropped compositing.
//!
//! Every helper here works on tiny-skia types and display-list operations
//! only; it is a leaf module so the renderer's drawing modules can depend on
//! it without introducing a module cycle.

use crate::DrawOp;
use tiny_skia::{IntSize, Mask, Pixmap, PixmapMut, PixmapRef, Transform};
use torcular_display::ClipStroke;
use torcular_layout::Rect;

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
    pub(crate) fn intersects(&self, bbox: (f32, f32, f32, f32), margin: f32) -> bool {
        bbox.0 < self.x + self.width + margin
            && bbox.0 + bbox.2 > self.x - margin
            && bbox.1 < self.y + self.height + margin
            && bbox.1 + bbox.3 > self.y - margin
    }
}

/// Device-space bounds of a display-list bbox, or `None` when the bbox is
/// empty/degenerate (conservatively treated as visible).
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
    let scale = transform
        .sx
        .abs()
        .max(transform.sy.abs())
        .max(transform.kx.abs())
        .max(transform.ky.abs());
    let stroke_margin =
        |width: f32, miter_limit: f32| 8.0 + width * scale * miter_limit.clamp(1.0, 20.0) * 2.0;
    match op {
        DrawOp::Path {
            stroke: Some(_),
            width,
            stroke_style,
            ..
        } => stroke_margin(
            *width,
            stroke_style
                .as_ref()
                .map_or(10.0, |style| style.miter_limit),
        ),
        DrawOp::Clip {
            stroke: Some(stroke),
            ..
        } => stroke_margin(
            stroke.width,
            stroke
                .style
                .as_ref()
                .map_or(10.0, |style| style.miter_limit),
        ),
        _ => 8.0,
    }
}

/// f32 device extents `(left, top, right, bottom)`; an empty extent has
/// left/right and top/bottom inverted so unions ignore it.
type Extents = (f32, f32, f32, f32);

fn empty_extents() -> Extents {
    (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    )
}

fn extents_are_empty(extents: Extents) -> bool {
    extents.2 <= extents.0 || extents.3 <= extents.1
}

fn union_extents(a: Extents, b: Extents) -> Extents {
    if extents_are_empty(a) {
        return b;
    }
    if extents_are_empty(b) {
        return a;
    }
    (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))
}

fn op_extents(op: &DrawOp, transform: Transform) -> Option<Extents> {
    match op {
        DrawOp::Group { ops, .. }
        | DrawOp::SoftMask { ops, .. }
        | DrawOp::StencilMask { ops, .. } => ops_extents(ops, transform),
        DrawOp::CmykGroup { cmy, k, .. } => {
            let cmy = ops_extents(cmy, transform)?;
            let k = ops_extents(k, transform)?;
            Some(union_extents(cmy, k))
        }
        _ => {
            let bounds = device_bounds(op.bbox(), transform)?;
            let margin = cull_margin(op, transform);
            Some((
                bounds.0 - margin,
                bounds.1 - margin,
                bounds.0 + bounds.2 + margin,
                bounds.1 + bounds.3 + margin,
            ))
        }
    }
}

fn ops_extents(ops: &[DrawOp], transform: Transform) -> Option<Extents> {
    let mut total = empty_extents();
    for op in ops {
        let extents = op_extents(op, transform)?;
        total = union_extents(total, extents);
    }
    Some(total)
}

fn region_from_extents(
    extents: Extents,
    width: u32,
    height: u32,
    clip: Option<DeviceClip>,
) -> (i32, i32, u32, u32) {
    if extents_are_empty(extents) {
        return (0, 0, 0, 0);
    }
    let (min_x, min_y, max_x, max_y) = extents;
    if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
        return (0, 0, 0, 0);
    }
    let mut left = min_x.floor().max(0.0);
    let mut top = min_y.floor().max(0.0);
    let mut right = max_x.ceil().min(width as f32).max(0.0);
    let mut bottom = max_y.ceil().min(height as f32).max(0.0);
    if let Some(clip) = clip {
        left = left.max(clip.x.floor().max(0.0));
        top = top.max(clip.y.floor().max(0.0));
        right = right
            .min((clip.x + clip.width).ceil())
            .min(width as f32)
            .max(0.0);
        bottom = bottom
            .min((clip.y + clip.height).ceil())
            .min(height as f32)
            .max(0.0);
    }
    if right <= left || bottom <= top {
        return (0, 0, 0, 0);
    }
    let x0 = left.floor() as i32;
    let y0 = top.floor() as i32;
    let x1 = right.ceil() as i32;
    let y1 = bottom.ceil() as i32;
    if x1 <= x0 || y1 <= y0 {
        return (0, 0, 0, 0);
    }
    (x0, y0, (x1 - x0) as u32, (y1 - y0) as u32)
}

/// Device-space pixel region that `ops` can paint, clamped to the canvas
/// and optional active clip.  `None` means at least one operation has no
/// usable bbox, so the caller must fall back to the whole canvas.  A zero
/// width or height means the operations paint nothing in the region.
pub(crate) fn ops_device_region(
    ops: &[DrawOp],
    transform: Transform,
    width: u32,
    height: u32,
    clip: Option<DeviceClip>,
) -> Option<(i32, i32, u32, u32)> {
    let extents = ops_extents(ops, transform)?;
    Some(region_from_extents(extents, width, height, clip))
}

#[cfg(test)]
thread_local! {
    static FORCE_FULL_LAYERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only switch that disables temporary-layer cropping so regression
/// tests can compare the cropped path byte-for-byte with the full-canvas one.
#[cfg(test)]
pub(crate) fn with_full_canvas_layers<T>(f: impl FnOnce() -> T) -> T {
    FORCE_FULL_LAYERS.with(|flag| {
        let previous = flag.replace(true);
        let result = f();
        flag.set(previous);
        result
    })
}

#[cfg(test)]
fn full_canvas_layers_forced() -> bool {
    FORCE_FULL_LAYERS.with(std::cell::Cell::get)
}

/// Device-space pixel region of a display-list bbox with no extra stroke
/// margin, clamped to the canvas and optional active clip.
pub(crate) fn bbox_device_region(
    bbox: Rect,
    transform: Transform,
    width: u32,
    height: u32,
    clip: Option<DeviceClip>,
) -> Option<(i32, i32, u32, u32)> {
    let (left, top, bbox_width, bbox_height) = device_bounds(bbox, transform)?;
    Some(region_from_extents(
        (left, top, left + bbox_width, top + bbox_height),
        width,
        height,
        clip,
    ))
}

/// Device-space pixel region a stroked clip path can cover, including the
/// stroke band's join/cap margin, clamped to the canvas and active clip.
pub(crate) fn stroke_clip_device_region(
    bbox: Rect,
    stroke: &ClipStroke,
    transform: Transform,
    width: u32,
    height: u32,
    clip: Option<DeviceClip>,
) -> Option<(i32, i32, u32, u32)> {
    let (left, top, bbox_width, bbox_height) = device_bounds(bbox, transform)?;
    let scale = (transform.sx * transform.sx
        + transform.kx * transform.kx
        + transform.ky * transform.ky
        + transform.sy * transform.sy)
        .sqrt();
    let miter = stroke
        .style
        .as_ref()
        .map_or(10.0, |style| style.miter_limit.clamp(1.0, 20.0));
    let margin = 8.0 + stroke.width * scale * miter * 2.0;
    Some(region_from_extents(
        (
            left - margin,
            top - margin,
            left + bbox_width + margin,
            top + bbox_height + margin,
        ),
        width,
        height,
        clip,
    ))
}

/// Turns a known device region into the buffer region a temporary layer
/// should use: empty regions stay empty (nothing to allocate), regions that
/// cover almost the whole canvas keep the canvas rectangle, and small ones
/// stay cropped.
pub(crate) fn bounded_layer_region(
    region: (i32, i32, u32, u32),
    width: u32,
    height: u32,
) -> (i32, i32, u32, u32) {
    if region.2 == 0 || region.3 == 0 {
        return region;
    }
    #[cfg(test)]
    if full_canvas_layers_forced() {
        return (0, 0, width, height);
    }
    let full = region.0 == 0 && region.1 == 0 && region.2 == width && region.3 == height;
    let area = u64::from(region.2) * u64::from(region.3);
    let canvas_area = u64::from(width) * u64::from(height);
    if full || area.saturating_mul(10) >= canvas_area.saturating_mul(9) {
        return (0, 0, width, height);
    }
    region
}

/// Union of two known device regions.
pub(crate) fn union_regions(
    a: (i32, i32, u32, u32),
    b: (i32, i32, u32, u32),
) -> (i32, i32, u32, u32) {
    if a.2 == 0 || a.3 == 0 {
        return b;
    }
    if b.2 == 0 || b.3 == 0 {
        return a;
    }
    let left = a.0.min(b.0);
    let top = a.1.min(b.1);
    let right = (a.0 + a.2 as i32).max(b.0 + b.2 as i32);
    let bottom = (a.1 + a.3 as i32).max(b.1 + b.3 as i32);
    (left, top, (right - left) as u32, (bottom - top) as u32)
}

/// Device-space union of a group's child operations, clamped to the canvas
/// and optional active clip.
///
/// `None` means "use the whole canvas": at least one child has no usable
/// bbox, or the group is large enough that copying it out and back is not
/// worth it.  An empty rectangle means the group paints nothing.
pub(crate) fn group_device_bounds(
    ops: &[DrawOp],
    transform: Transform,
    width: u32,
    height: u32,
    clip: Option<DeviceClip>,
) -> Option<(i32, i32, u32, u32)> {
    let region = ops_device_region(ops, transform, width, height, clip)?;
    if region.2 == 0 || region.3 == 0 {
        return Some((0, 0, 0, 0));
    }
    #[cfg(test)]
    if full_canvas_layers_forced() {
        return None;
    }
    let (x0, y0) = (region.0, region.1);
    let x1 = x0 + region.2 as i32;
    let y1 = y0 + region.3 as i32;
    // A large group is cheaper to render in place than to copy out and back.
    if (x0 == 0 && y0 == 0 && x1 >= width as i32 && y1 >= height as i32)
        || f64::from(region.2) * f64::from(region.3) >= f64::from(width) * f64::from(height) * 0.9
    {
        return None;
    }
    Some(region)
}

/// Offset transform for rendering into a layer whose top-left is `region`
/// in parent device space.
pub(crate) fn translate_region_transform(
    transform: Transform,
    region: (i32, i32, u32, u32),
) -> Transform {
    if region.0 == 0 && region.1 == 0 {
        transform
    } else {
        transform.post_translate(-(region.0 as f32), -(region.1 as f32))
    }
}

pub(crate) enum LayerError {
    Cancelled,
    Allocate,
}

/// Copies a device-space rectangle out of the page canvas, raw bytes.
pub(crate) fn copy_canvas_region<F: Fn() -> bool>(
    canvas: &PixmapMut<'_>,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    cancelled: F,
) -> Result<Pixmap, LayerError> {
    if cancelled() {
        return Err(LayerError::Cancelled);
    }
    let canvas_w = canvas.width();
    let canvas_h = canvas.height();
    if x < 0
        || y < 0
        || width == 0
        || height == 0
        || u64::from(width) + x as u64 > u64::from(canvas_w)
        || u64::from(height) + y as u64 > u64::from(canvas_h)
    {
        return Err(LayerError::Allocate);
    }
    let mut out = Pixmap::new(width, height).ok_or(LayerError::Allocate)?;
    let src = canvas.as_ref().data();
    let src_stride = canvas_w as usize * 4;
    let dst_stride = width as usize * 4;
    let dst = out.data_mut();
    for row in 0..height as usize {
        if row & 15 == 0 && cancelled() {
            return Err(LayerError::Cancelled);
        }
        let s_off = (y as usize + row) * src_stride + x as usize * 4;
        let d_off = row * dst_stride;
        dst[d_off..d_off + dst_stride].copy_from_slice(&src[s_off..s_off + dst_stride]);
    }
    Ok(out)
}

pub(crate) fn copy_pixmap_into_canvas<F: Fn() -> bool>(
    canvas: &mut PixmapMut<'_>,
    source: PixmapRef,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    cancelled: F,
) -> Result<(), LayerError> {
    if cancelled() {
        return Err(LayerError::Cancelled);
    }
    let canvas_w = canvas.width();
    let canvas_h = canvas.height();
    if source.width() != width
        || source.height() != height
        || x < 0
        || y < 0
        || u64::from(width) + x as u64 > u64::from(canvas_w)
        || u64::from(height) + y as u64 > u64::from(canvas_h)
    {
        return Err(LayerError::Allocate);
    }
    let src = source.data();
    let src_stride = width as usize * 4;
    let dst_stride = canvas_w as usize * 4;
    let dst = canvas.data_mut();
    for row in 0..height as usize {
        if row & 15 == 0 && cancelled() {
            return Err(LayerError::Cancelled);
        }
        let s_off = row * src_stride;
        let d_off = (y as usize + row) * dst_stride + x as usize * 4;
        dst[d_off..d_off + src_stride].copy_from_slice(&src[s_off..s_off + src_stride]);
    }
    Ok(())
}

/// Composites `source` (already cropped to `region`) onto `canvas` only
/// inside `region`.  For a whole-canvas region this is the direct tiny-skia
/// composite; for a cropped region the destination rectangle is copied out,
/// composited at the same resolution and blend mode, then copied back, so
/// every blend mode and mask stays byte-identical to the full-canvas draw.
pub(crate) fn composite_pixmap_region<F: Fn() -> bool>(
    canvas: &mut PixmapMut<'_>,
    source: PixmapRef,
    region: (i32, i32, u32, u32),
    paint: &tiny_skia::PixmapPaint,
    mask: Option<&Mask>,
    cancelled: F,
) -> Result<(), LayerError> {
    let (x, y, width, height) = region;
    if width == 0 || height == 0 {
        return Ok(());
    }
    if x == 0 && y == 0 && width == canvas.width() && height == canvas.height() {
        canvas.draw_pixmap(x, y, source, paint, Transform::identity(), mask);
        return Ok(());
    }
    let mut destination = copy_canvas_region(canvas, x, y, width, height, &cancelled)?;
    destination
        .as_mut()
        .draw_pixmap(0, 0, source, paint, Transform::identity(), mask);
    copy_pixmap_into_canvas(
        canvas,
        destination.as_ref(),
        x,
        y,
        width,
        height,
        &cancelled,
    )
}

/// Applies a transfer LUT to a cropped mask.
pub(crate) fn apply_mask_transfer<F: Fn() -> bool>(
    mask: &mut Mask,
    transfer: &[u8; 256],
    cancelled: F,
) -> bool {
    for (chunk_index, chunk) in mask.data_mut().chunks_mut(65536).enumerate() {
        if chunk_index != 0 && cancelled() {
            return false;
        }
        for value in chunk {
            *value = transfer[*value as usize];
        }
    }
    true
}

/// Intersects a cropped local mask with the parent mask over its region.
pub(crate) fn limit_mask_to_region<F: Fn() -> bool>(
    local: &mut Mask,
    parent: &Mask,
    region: (i32, i32, u32, u32),
    cancelled: F,
) -> bool {
    let (x, y, width, height) = region;
    if width == 0 || height == 0 {
        return true;
    }
    if local.width() != width || local.height() != height {
        return false;
    }
    let parent_w = parent.width();
    let parent_h = parent.height();
    if x < 0
        || y < 0
        || u64::from(width) + x as u64 > u64::from(parent_w)
        || u64::from(height) + y as u64 > u64::from(parent_h)
    {
        return false;
    }
    let parent_data = parent.data();
    let local_data = local.data_mut();
    let width = width as usize;
    let parent_w = parent_w as usize;
    for row in 0..height as usize {
        if row & 63 == 0 && cancelled() {
            return false;
        }
        let l_off = row * width;
        let p_off = (y as usize + row) * parent_w + x as usize;
        for (destination, source) in local_data[l_off..l_off + width]
            .iter_mut()
            .zip(&parent_data[p_off..p_off + width])
        {
            *destination = (*destination).min(*source);
        }
    }
    true
}

/// Copies the rectangle of a full-canvas mask that corresponds to `region`
/// into a standalone cropped mask.
pub(crate) fn crop_mask_region<F: Fn() -> bool>(
    parent: &Mask,
    region: (i32, i32, u32, u32),
    cancelled: F,
) -> Option<Mask> {
    let (x, y, width, height) = region;
    if width == 0 || height == 0 {
        return Mask::from_vec(Vec::new(), IntSize::from_wh(width, height)?);
    }
    let parent_w = parent.width();
    let parent_h = parent.height();
    if x < 0
        || y < 0
        || u64::from(width) + x as u64 > u64::from(parent_w)
        || u64::from(height) + y as u64 > u64::from(parent_h)
    {
        return None;
    }
    let parent_data = parent.data();
    let parent_w = parent_w as usize;
    let width = width as usize;
    let mut data = Vec::with_capacity(width * height as usize);
    for row in 0..height as usize {
        if row & 63 == 0 && cancelled() {
            return None;
        }
        let offset = (y as usize + row) * parent_w + x as usize;
        data.extend_from_slice(&parent_data[offset..offset + width]);
    }
    Mask::from_vec(data, IntSize::from_wh(width as u32, height as u32)?)
}
