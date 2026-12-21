//! The first CPU backend.
//!
//! Paths and colours are real.  Text is deliberately drawn as a translucent
//! box for now: the display list carries the exact glyph origin and bbox, but
//! glyph outlines (embedded TrueType/CFF, Type3 procedures) are the next
//! slice.  The renderer says so in the CLI rather than pretending the boxes
//! are glyphs.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tiny_skia::{
    PremultipliedColorU8,
    Color, FillRule, IntSize, LineCap, LineJoin, Mask, Paint, PathBuilder, PathStroker, Pixmap,
    PixmapPaint, PixmapRef, RadialGradient, SpreadMode, Stroke, StrokeDash, Transform,
};
use torcular_layout::{PageBox, Point, Rect};

use crate::{
    Bpc, DisplayList, DrawOp, IccProfile, ImageColorSpace, ImageData, ImageFilter, InkPass,
    PathSegment, ShadingKind,
};

pub use torcular_display::Viewport;

/// Small non-cryptographic hasher for the renderer's hot pointer/key caches.
/// The std SipHash default is measurable next to a tiny glyph or image blit.
#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut value = self.0;
        value ^= value >> 33;
        value = value.wrapping_mul(0xff51_afd7_ed55_8ccd);
        value ^= value >> 33;
        value
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        debug_assert!(bytes.len() < 8);
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.0 = (self.0.rotate_left(8) ^ u64::from(value))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.0 = (self.0.rotate_left(16) ^ u64::from(value))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.0 = (self.0.rotate_left(32) ^ u64::from(value))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;

/// tiny-skia wants its own transform type; the page geometry lives in
/// torcular-display so every backend shares it.
pub fn skia_transform(affine: torcular_display::Affine) -> Transform {
    Transform::from_row(
        affine.sx, affine.kx, affine.ky, affine.sy, affine.tx, affine.ty,
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderError {
    pub message: String,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RenderError {}

impl RenderError {
    pub fn cancelled() -> Self {
        Self {
            message: "render cancelled".to_string(),
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.message == "render cancelled"
    }
}

/// A shared cancellation flag.  Renders check it between display-list
/// operations and abort with [`RenderError::cancelled`] once it is set.
#[derive(Clone, Default)]
pub struct CancelHandle(Arc<AtomicBool>);

impl CancelHandle {
    pub fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

thread_local! {
    /// The CMYK group profile a pass is being rendered into.  Like
    /// ACTIVE_CANCEL this is a dynamic scope: `DrawOp::CmykGroup` sets it for
    /// the duration of its two pass renders so image decoding can convert
    /// samples into the group's space (ISO 32000-1 11.6.6) without threading
    /// a parameter through every recursive draw entry point.
    static INK_DEST: RefCell<Option<Arc<IccProfile>>> = const { RefCell::new(None) };
}

struct InkDestScope(Option<Arc<IccProfile>>);

impl Drop for InkDestScope {
    fn drop(&mut self) {
        let saved = self.0.take();
        INK_DEST.with(|slot| *slot.borrow_mut() = saved);
    }
}

fn enter_ink_group(icc: Option<&Arc<IccProfile>>) -> InkDestScope {
    let saved = INK_DEST.with(|slot| slot.replace(icc.cloned()));
    InkDestScope(saved)
}

fn current_ink_dest() -> Option<Arc<IccProfile>> {
    INK_DEST.with(|slot| slot.borrow().clone())
}

thread_local! {
    /// The active render's cancel handle.  A TLS slot threads the flag
    /// through every recursive `draw_ops` entry point (transparency
    /// groups, soft masks, patterns) without changing their signatures.
    static ACTIVE_CANCEL: RefCell<Option<CancelHandle>> = const { RefCell::new(None) };
    /// Wall-clock deadline for the active render.  Unlike the flag this
    /// works on a single thread: a browser worker can bound a pathological
    /// page without any cross-thread signalling.
    static RENDER_DEADLINE: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
}

/// Runs `f` with a wall-clock deadline: past it, every render in scope
/// aborts with [`RenderError::cancelled`].
pub fn with_render_deadline<T>(deadline: Option<std::time::Instant>, f: impl FnOnce() -> T) -> T {
    RENDER_DEADLINE.with(|slot| {
        let previous = slot.replace(deadline);
        let result = f();
        slot.set(previous);
        result
    })
}

/// Installs `handle` for the duration of `f`; nested renders keep the
/// innermost handle.  Returns the render's result unchanged on success.
pub fn with_cancel_handle<T>(
    handle: CancelHandle,
    f: impl FnOnce() -> T,
) -> T {
    ACTIVE_CANCEL.with(|slot| {
        let previous = slot.borrow_mut().replace(handle);
        let result = f();
        *slot.borrow_mut() = previous;
        result
    })
}

fn render_cancelled() -> bool {
    if ACTIVE_CANCEL.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(CancelHandle::is_cancelled)
    }) {
        return true;
    }
    RENDER_DEADLINE.with(Cell::get).is_some_and(|deadline| std::time::Instant::now() >= deadline)
}

pub fn render(list: &DisplayList, viewport: &Viewport) -> Result<Pixmap, RenderError> {
    let width = viewport.pixel_width();
    let height = viewport.pixel_height();
    let mut pixmap = Pixmap::new(width, height).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} pixmap"),
    })?;

    // The page is itself an isolated group over the paper (ISO 32000-1
    // 11.4.7), so its backdrop is transparent until a mark paints it.  That
    // is what a non-isolated group inside the page blends with: a /BM that
    // reaches bare paper is applied against transparency, not against white
    // (pdfium leaves the page group's backdrop unpainted until flattening;
    // pdf.js starts from a transparent canvas, canvas.js beginDrawing).
    let transform = skia_transform(viewport.transform());
    let mut canvas = pixmap.as_mut();
    draw_ops(&mut canvas, &list.ops, transform, viewport, None)?;
    flatten_over_white(pixmap)
}


/// Category colours for [type_map].  Keep in sync with
/// tools/raster-live-diff.py (KIND_COLORS).
pub const TYPE_TEXT: [u8; 3] = [220, 30, 30];
pub const TYPE_IMAGE: [u8; 3] = [30, 90, 220];
pub const TYPE_TILING: [u8; 3] = [170, 40, 200];
pub const TYPE_SHADING: [u8; 3] = [240, 180, 0];
pub const TYPE_VECTOR: [u8; 3] = [30, 160, 60];

/// Builds a page-sized map that labels each painted region by operation kind:
/// text, image, tiling pattern, shading or vector path.
///
/// Blocks are painted in display-list order, so a later mark overwrites an
/// earlier one (text on an image wins).  Only bounding boxes are painted, not
/// the exact geometry: the map is coarser than the render and is meant for
/// attributing a difference block to the kind of content that lives there.
/// Page-sized background fills are skipped so an empty area stays background
/// instead of turning into "vector".
pub fn type_map(list: &DisplayList, viewport: &Viewport) -> Result<Pixmap, RenderError> {
    let width = viewport.pixel_width();
    let height = viewport.pixel_height();
    let mut pixmap = Pixmap::new(width, height).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} type map"),
    })?;
    let mut canvas = pixmap.as_mut();
    let transform = skia_transform(viewport.transform());
    for (want, colour) in [
        (TypeKind::Shading, TYPE_SHADING),
        (TypeKind::Vector, TYPE_VECTOR),
        (TypeKind::Tiling, TYPE_TILING),
        (TypeKind::Image, TYPE_IMAGE),
        (TypeKind::Text, TYPE_TEXT),
    ] {
        paint_type_map(&mut canvas, &list.ops, transform, want, colour);
    }
    Ok(pixmap)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TypeKind {
    Shading,
    Vector,
    Tiling,
    Image,
    Text,
}

/// Paints one category in isolation.  Categories are painted in priority
/// order (shading < vector < tiling < image < text), not display-list order:
/// a translucent shading or a page-wide gradient bbox must not overwrite the
/// pattern or image it lies under, while a label on an image must still read
/// as text.
fn paint_type_map(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    ops: &[DrawOp],
    transform: Transform,
    want: TypeKind,
    colour: [u8; 3],
) {
    let page_area = f64::from(canvas.width()) * f64::from(canvas.height());
    for op in ops {
        match op {
            DrawOp::Group { ops, .. } | DrawOp::SoftMask { ops, .. } | DrawOp::Clip { ops, .. } => {
                paint_type_map(canvas, ops, transform, want, colour);
            }
            DrawOp::CmykGroup { cmy, k, .. } => {
                paint_type_map(canvas, cmy, transform, want, colour);
                paint_type_map(canvas, k, transform, want, colour);
            }
            // A stencil-masked fill is a tiled/patterned mark; its child ops
            // are the pattern paint, not independently laid-out content.
            DrawOp::StencilMask { bbox, .. } => {
                if want == TypeKind::Tiling {
                    paint_type_bbox(canvas, *bbox, transform, colour, 0.0);
                }
            }
            DrawOp::TilingPattern { bbox, .. } => {
                if want == TypeKind::Tiling {
                    paint_type_bbox(canvas, *bbox, transform, colour, 0.0);
                }
            }
            DrawOp::Shading { bbox, .. } => {
                if want == TypeKind::Shading {
                    paint_type_bbox(canvas, *bbox, transform, colour, 0.0);
                }
            }
            DrawOp::Image { bbox, .. } => {
                if want == TypeKind::Image {
                    paint_type_bbox(canvas, *bbox, transform, colour, 0.0);
                }
            }
            DrawOp::Glyph { bbox, .. }
            | DrawOp::GlyphRun { bbox, .. }
            | DrawOp::GlyphPath { bbox, .. } => {
                if want == TypeKind::Text {
                    paint_type_bbox(canvas, *bbox, transform, colour, 0.0);
                }
            }
            DrawOp::Path {
                bbox,
                stroke,
                width,
                glyph,
                ..
            } => {
                let kind = if glyph.is_some() {
                    TypeKind::Text
                } else {
                    TypeKind::Vector
                };
                if kind != want {
                    continue;
                }
                // A full-page fill is the paper/background, not content.
                if stroke.is_none() {
                    if let Some((_, _, w, h)) = device_bounds(*bbox, transform) {
                        if f64::from(w) * f64::from(h) >= page_area * 0.9 {
                            continue;
                        }
                    }
                }
                let margin = if stroke.is_some() {
                    let scale = transform
                        .sx
                        .abs()
                        .max(transform.sy.abs())
                        .max(transform.kx.abs())
                        .max(transform.ky.abs());
                    (width * scale * 0.5 + 1.0).clamp(1.0, 64.0)
                } else {
                    1.0
                };
                paint_type_bbox(canvas, *bbox, transform, colour, margin);
            }
        }
    }
}

fn paint_type_bbox(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    bbox: Rect,
    transform: Transform,
    colour: [u8; 3],
    margin: f32,
) {
    let Some((min_x, min_y, max_x, max_y)) = device_extents(bbox, transform) else {
        return;
    };
    let (x, y) = (min_x - margin, min_y - margin);
    let (width, height) = (max_x - min_x + 2.0 * margin, max_y - min_y + 2.0 * margin);
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    let Some(rect) = tiny_skia::Rect::from_xywh(x, y, width, height) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color_rgba8(colour[0], colour[1], colour[2], 255);
    paint.anti_alias = false;
    canvas.fill_rect(rect, &paint, Transform::identity(), None);
}

/// Device-space extents including degenerate boxes (a horizontal rule has a
/// zero-height path bbox but still paints its stroke width).
fn device_extents(bbox: Rect, transform: Transform) -> Option<(f32, f32, f32, f32)> {
    let width = bbox.right.saturating_sub(bbox.left);
    let height = bbox.top.saturating_sub(bbox.bottom);
    if width < 0 || height < 0 {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in [
        (bbox.left, bbox.bottom),
        (bbox.left, bbox.top),
        (bbox.right, bbox.bottom),
        (bbox.right, bbox.top),
    ] {
        let mut point = tiny_skia::Point::from_xy(
            x as f32 / 1_000_000.0,
            y as f32 / 1_000_000.0,
        );
        transform.map_point(&mut point);
        if !point.x.is_finite() || !point.y.is_finite() {
            return None;
        }
        min_x = min_x.min(point.x);
        min_y = min_y.min(point.y);
        max_x = max_x.max(point.x);
        max_y = max_y.max(point.y);
    }
    Some((min_x, min_y, max_x, max_y))
}

/// Composites a transparent page raster onto white paper.
///
/// Every group composite inside the page has already been resolved against
/// the page's real backdrop, so this is a plain source-over of the whole
/// page: the paper is only materialised at the end.
fn flatten_over_white(mut pixmap: Pixmap) -> Result<Pixmap, RenderError> {
    // Equivalent to drawing the premultiplied pixmap over an opaque white
    // bitmap with SourceOver, matching tiny-skia's high-precision stages
    // (`load_8888` normalization, `mad(dst, 1 - src_a, src)`, round ties-even)
    // but in place and without a second full-page allocation or pattern
    // pipeline pass.
    const FACTOR: f32 = 1.0 / 255.0;
    let white = 255.0f32 * FACTOR;
    let round_u8 = |value: f32| -> u8 {
        (value.max(0.0).min(1.0) * 255.0).round_ties_even() as u8
    };
    let data = pixmap.data_mut();
    for pixel in data.as_chunks_mut::<4>().0 {
        let source_alpha = pixel[3];
        if source_alpha == 255 {
            continue;
        }
        let sa = f32::from(source_alpha) * FACTOR;
        let white_term = white * (1.0 - sa);
        let out_r = white_term + f32::from(pixel[0]) * FACTOR;
        let out_g = white_term + f32::from(pixel[1]) * FACTOR;
        let out_b = white_term + f32::from(pixel[2]) * FACTOR;
        let out_a = white_term + sa;
        pixel[0] = round_u8(out_r);
        pixel[1] = round_u8(out_g);
        pixel[2] = round_u8(out_b);
        pixel[3] = round_u8(out_a);
    }
    Ok(pixmap)
}

/// Rasterises one device-space tile of a page.
///
/// `x`/`y` are the tile's top-left pixel in the full page raster described by
/// `viewport`; `width`/`height` are its pixel size.  The transform is the
/// page transform translated by the tile origin, so the tile carries exactly
/// the same geometry as the corresponding region of [`render`] while only
/// `width * height` pixels are allocated.  Analytic antialiasing can differ by
/// a few coverage steps on edge pixels (tiny-skia is not bit-invariant across
/// pixmap sizes), so tiles are visually identical rather than byte-identical.
/// This is what
/// keeps a large page (or a high dpi zoom) from requiring a full-page RGBA
/// buffer; callers render the tiles they need and cache them.
pub fn render_tile(
    list: &DisplayList,
    viewport: &Viewport,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<Pixmap, RenderError> {
    // One pixel of bleed on each side keeps analytic antialiasing identical
    // to the full-page render: a path that is clipped exactly at the tile
    // boundary can otherwise shift edge coverage by a few steps.
    const BLEED: u32 = 1;
    let padded_width = width.max(1) + 2 * BLEED;
    let padded_height = height.max(1) + 2 * BLEED;
    let mut padded = Pixmap::new(padded_width, padded_height).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} tile"),
    })?;

    let full = skia_transform(viewport.transform());
    let transform = Transform::from_row(
        full.sx,
        full.ky,
        full.kx,
        full.sy,
        full.tx - x as f32 + BLEED as f32,
        full.ty - y as f32 + BLEED as f32,
    );
    draw_ops_culled(
        &mut padded.as_mut(),
        &list.ops,
        transform,
        viewport,
        None,
        Some(DeviceClip {
            x: BLEED as f32,
            y: BLEED as f32,
            width: width as f32,
            height: height as f32,
        }),
        true,
    )?;

    if BLEED == 0 {
        return flatten_over_white(padded);
    }
    let mut tile = Pixmap::new(width.max(1), height.max(1)).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} tile"),
    })?;
    for row in 0..height.max(1) {
        let src = ((row + BLEED) * padded_width + BLEED) as usize * 4;
        let dst = (row * width.max(1)) as usize * 4;
        let len = width.max(1) as usize * 4;
        tile.data_mut()[dst..dst + len].copy_from_slice(&padded.data()[src..src + len]);
    }
    flatten_over_white(tile)
}

/// Rasterises one page in horizontal bands on native threads.  Each band is
/// produced by render_tile, so the display list and per-op work are unchanged;
/// only scheduling is parallel.  threads is clamped to the page height and to
/// one, which keeps the serial renderer as the fallback.  The render deadline
/// and cancel handle are thread-local and therefore do not cross these
/// workers; callers that need deadline cancellation must use serial render.
#[cfg(not(target_arch = "wasm32"))]
pub fn render_parallel(
    list: &DisplayList,
    viewport: &Viewport,
    threads: usize,
) -> Result<Pixmap, RenderError> {
    let width = viewport.pixel_width();
    let height = viewport.pixel_height();
    let threads = threads.max(1).min(height.max(1) as usize);
    if threads <= 1 || width == 0 || height == 0 {
        return render(list, viewport);
    }
    let mut output = Pixmap::new(width, height).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} pixmap"),
    })?;
    let band = height.div_ceil(threads as u32);
    // Image caches are thread-local; split the budget so N bands cannot
    // multiply the configured image memory by N.
    let image_budget = image_cache_budget().max(1) / threads;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for index in 0..threads {
            let y = index as u32 * band;
            if y >= height {
                break;
            }
            let rows = band.min(height - y);
            handles.push((
                y,
                scope.spawn(move || {
                    set_image_cache_budget(image_budget);
                    render_tile(list, viewport, 0, y, width, rows)
                }),
            ));
        }
        for (y, handle) in handles {
            let tile = handle
                .join()
                .map_err(|_| RenderError {
                    message: "parallel render worker panicked".to_string(),
                })??;
            let row_bytes = width.max(1) as usize * 4;
            let rows = tile.height().min(height - y) as usize;
            for row in 0..rows {
                let src = row * row_bytes;
                let dst = (y as usize + row) * row_bytes;
                output.data_mut()[dst..dst + row_bytes]
                    .copy_from_slice(&tile.data()[src..src + row_bytes]);
            }
        }
        Ok::<(), RenderError>(())
    })?;
    Ok(output)
}

pub fn write_png(pixmap: &Pixmap, path: &Path) -> Result<(), RenderError> {
    write_png_with_speed(pixmap, path, false)
}

/// Writes a PNG with the canonical encoder settings by default.  `fast`
/// selects the zlib "fast" level: pixels are identical but the compressed
/// bytes (and file size) differ, so callers opt in explicitly.
pub fn write_png_with_speed(
    pixmap: &Pixmap,
    path: &Path,
    fast: bool,
) -> Result<(), RenderError> {
    let file = std::fs::File::create(path).map_err(|error| RenderError {
        message: format!("{}: {error}", path.display()),
    })?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, pixmap.width(), pixmap.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    if fast {
        encoder.set_compression(png::Compression::Fast);
    }
    let mut writer = encoder.write_header().map_err(|error| RenderError {
        message: format!("{}: {error}", path.display()),
    })?;
    writer
        .write_image_data(pixmap.data())
        .map_err(|error| RenderError {
            message: format!("{}: {error}", path.display()),
        })?;
    Ok(())
}

/// Draws a list of operations, grouping consecutive bitmap-glyph paths of one
/// text run so their origins can be snapped with pdfium's accumulated-advance
/// correction.
fn draw_ops(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    ops: &[DrawOp],
    transform: Transform,
    viewport: &Viewport,
    mask: Option<&Mask>,
) -> Result<(), RenderError> {
    draw_ops_culled(canvas, ops, transform, viewport, mask, None, true)
}

#[allow(clippy::too_many_arguments)]
fn draw_ops_sub_canvas(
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
struct DeviceClip {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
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
fn exact_aa_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("TORCULAR_SUPERSAMPLE_AA").is_none())
}

fn fill_path_with_aa(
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
fn stroke_path_with_aa(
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
fn mask_fill_path_with_aa(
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

fn device_bounds(bbox: Rect, transform: Transform) -> Option<(f32, f32, f32, f32)> {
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
fn cull_margin(op: &DrawOp, transform: Transform) -> f32 {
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
fn group_device_bounds(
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
fn copy_canvas_region(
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
fn combine_cmyk(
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
fn gray_premultiplied(pixmap: &mut Pixmap) {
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
/// row * YStep)`, transformed to the device and rounded to the pixel — the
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
fn tile_origin(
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
        DrawOp::Path { glyph: Some(glyph), .. } => Some(glyph.as_ref()),
        DrawOp::GlyphPath { glyph, .. } => Some(glyph),
        _ => None,
    }
}

fn draw_ops_culled(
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
fn glyph_run_shifts(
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
    // Reuse the output vector for the unsnapped device origins instead of
    // allocating a third per-run Vec.
    let mut snapped = Vec::with_capacity(glyphs.len());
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
fn glyph_bitmap_matrix(device: Transform, rotated_page: bool) -> [f64; 4] {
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

fn blit_glyph_mask(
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
        let mask_start = (y - origin_y) as usize * mask_width as usize + (start_x - origin_x) as usize;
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
fn blend_glyph_source(
    pixel: &mut PremultipliedColorU8,
    source: [u8; 4],
    outer_coverage: u8,
) {
    let source_red = source[0];
    let source_green = source[1];
    let source_blue = source[2];
    let source_alpha = source[3];
    if source_alpha == 255 && outer_coverage == 255 {
        *pixel = PremultipliedColorU8::from_rgba(
            source_red,
            source_green,
            source_blue,
            255,
        )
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
    let Some(mut glyph_mask) = Mask::new(width as u32, height as u32) else {
        return Ok(false);
    };
    if exact_aa_enabled() {
        glyph_mask.fill_path_exact_aa(&device, FillRule::Winding, true, local);
    } else {
        glyph_mask.fill_path(&device, FillRule::Winding, true, local);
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
    Ok(true)
}

fn draw_glyph_run(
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
        if let Some(glyph) = op_glyph(op) {
            if glyphs
                .last()
                .is_none_or(|last| last.origin != glyph.origin || last.advance != glyph.advance)
            {
                glyphs.push(*glyph);
            }
        }
    }
    let shifts = glyph_run_shifts(&glyphs, transform, viewport);
    let mut cursor = 0usize;
    for op in ops {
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
            canvas,
            effective,
            *glyph,
            snapped_x,
            snapped_y,
            transform,
            viewport,
            mask,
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
fn page_delta(transform: Transform, dx: f32, dy: f32) -> (f32, f32) {
    let Some(inverse) = transform.invert() else {
        return (dx, dy);
    };
    let mut zero = tiny_skia::Point::from_xy(0.0, 0.0);
    inverse.map_point(&mut zero);
    let mut delta = tiny_skia::Point::from_xy(dx, dy);
    inverse.map_point(&mut delta);
    (delta.x - zero.x, delta.y - zero.y)
}

fn translate_segments(segments: &mut [PathSegment], dx: f32, dy: f32) {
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

fn hash_clip_point(
    lo: &mut u64,
    hi: &mut u64,
    transform: Transform,
    x: f32,
    y: f32,
) {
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
) -> ClipMaskKey {
    let mut lo = 0xcbf2_9ce4_8422_2325u64;
    let mut hi = 0x9e37_79b9_7f4a_7c15u64;
    mix_clip_hash(&mut lo, &mut hi, u64::from(width));
    mix_clip_hash(&mut lo, &mut hi, u64::from(height));
    mix_clip_hash(&mut lo, &mut hi, u64::from(even_odd));
    for segment in segments.iter() {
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
        (bbox.left as f32 / 1_000_000.0, bbox.bottom as f32 / 1_000_000.0),
        (bbox.right as f32 / 1_000_000.0, bbox.bottom as f32 / 1_000_000.0),
        (bbox.right as f32 / 1_000_000.0, bbox.top as f32 / 1_000_000.0),
        (bbox.left as f32 / 1_000_000.0, bbox.top as f32 / 1_000_000.0),
    ];
    for (x, y) in corners {
        hash_clip_point(&mut lo, &mut hi, transform, x, y);
    }
    ClipMaskKey {
        width,
        height,
        lo,
        hi,
    }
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
fn blit_opaque_pixmap(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    source: PixmapRef,
    x: i32,
    y: i32,
) {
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
    let round_u8 = |value: f32| -> u8 {
        (value.max(0.0).min(1.0) * 255.0).round_ties_even() as u8
    };
    let start_x = (left - x) as usize;
    let start_y = (top - y) as usize;
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let src = source.data();
    let src_stride = source_w as usize * 4;
    let dst_stride = canvas_w as usize * 4;
    let mask_data = mask.data();
    let dst = canvas.data_mut();
    for row in 0..height {
        let sy = start_y + row;
        let cy = top as usize + row;
        let s_row = sy * src_stride + start_x * 4;
        let d_row = cy * dst_stride + left as usize * 4;
        let m_row = cy * canvas_w as usize + left as usize;
        for column in 0..width {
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
) {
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
    const FACTOR: f32 = 1.0 / 255.0;
    let round_u8 = |value: f32| -> u8 {
        (value.max(0.0).min(1.0) * 255.0).round_ties_even() as u8
    };
    let start_x = (left - x) as usize;
    let start_y = (top - y) as usize;
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let src = source.data();
    let src_stride = source_w as usize * 4;
    let dst_stride = canvas_w as usize * 4;
    let dst = canvas.data_mut();
    for row in 0..height {
        let sy = start_y + row;
        let cy = top as usize + row;
        let s_row = sy * src_stride + start_x * 4;
        let d_row = cy * dst_stride + left as usize * 4;
        for column in 0..width {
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

fn draw_op(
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
                fill_path_with_aa(
                    canvas,
                    &path,
                    &paint,
                    FillRule::Winding,
                    placed,
                    mask,
                );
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
                // magnify axis — a minify axis keeps the area filter.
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
            // the SAME device transform mtObj2Device already contains —
            // row-vector products, so the inverse chain the pixel walks is
            // buffer^-1 * device^-1 * ctm^-1 * parent^-1 * Matrix^-1: the
            // device transform applies TWICE.  The recorded shading matrix
            // here is Matrix*ctm (pattern -> page); the viewport rides in
            // `transform`, so on the page canvas the pdfium-faithful
            // inverse is matrix^-1 * transform^-1 * transform^-1 — the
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
                    let affordable =
                        area.saturating_mul(4) <= canvas_area && area.saturating_mul(4) <= 16 * 1024 * 1024;
                    let single = single_normal_leaf(ops);
                    if mask.is_none() && single && affordable {
                        let Some((mut cropped, mut cropped_mask)) =
                            take_clip_buffers(rect_w, rect_h)
                        else {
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
                                let mask_key = (area <= CLIP_MASK_CACHE_MAX_MASK as u64).then(|| {
                                    clip_mask_key(
                                        segments, *bbox, *even_odd, offset, rect_w, rect_h,
                                    )
                                });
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
                                blit_pixmap_source_over(canvas, cropped.as_ref(), left, top);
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
                Some(clip_mask_key(
                    segments,
                    *bbox,
                    *even_odd,
                    transform,
                    canvas.width(),
                    canvas.height(),
                ))
            } else {
                None
            };
            let cached = cache_key.and_then(|key| clip_mask_cache_get(&key));
            let mut local = if cached.is_none() {
                Some(take_mask_scratch(canvas.width(), canvas.height()).ok_or_else(|| {
                    RenderError {
                        message: "cannot allocate a clip mask".to_string(),
                    }
                })?)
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
                    let mut band = Pixmap::new(canvas.width(), canvas.height()).ok_or_else(
                        || RenderError {
                            message: "cannot allocate a stroke clip mask".to_string(),
                        },
                    )?;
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
                    *local = Mask::from_pixmap(band.as_ref(), tiny_skia::MaskType::Alpha);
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
                        clip_mask_cache_insert(key, local);
                    }
                }
            }
            if let (Some(parent), Some(local)) = (mask, local.as_mut()) {
                for (dst, source) in local.data_mut().iter_mut().zip(parent.data()) {
                    *dst = (*dst).min(*source);
                }
            }
            let mut combined = if mask.is_some() && local.is_none() {
                let parent = mask.expect("checked");
                let source = cached
                    .as_deref()
                    .expect("clip mask is either cached or allocated");
                let mut combined = take_mask_scratch(canvas.width(), canvas.height()).ok_or_else(
                    || RenderError {
                        message: "cannot allocate a clip mask".to_string(),
                    },
                )?;
                for ((dst, a), b) in combined
                    .data_mut()
                    .iter_mut()
                    .zip(parent.data())
                    .zip(source.data())
                {
                    *dst = (*a).min(*b);
                }
                Some(combined)
            } else {
                None
            };
            let mask_for_draw: &Mask = if let Some(local) = local.as_ref() {
                local
            } else if let Some(combined) = combined.as_ref() {
                combined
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
            if let Some(local) = local.take() {
                return_mask_scratch(local);
            }
            if let Some(combined) = combined.take() {
                return_mask_scratch(combined);
            }
            draw_result?;
        }
    }
    Ok(())
}

/// The tiny-skia stroke parameters for a PDF stroke width and style.
/// The stroke outline of `path` drawn in the isotropic space and put back
/// through the residual shape matrix, so a non-uniform CTM gets the elliptical
/// pen PDF asks for (`cfx_agg_devicedriver.cpp:1656-1676`).
fn anisotropic_outline(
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

fn stroke_spec(width: f32, style: Option<&crate::StrokeStyle>, viewport: &Viewport) -> Stroke {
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
const PDFIUM_STRETCH_MAX_PIXELS: u64 = 16 << 20;

/// pdfium forces bilinear sampling for images whose decoded bitmap exceeds
/// `kHugeImageSize` (60,000,000 bytes; cpdf_dib.h:39,
/// cpdf_imagerenderer.cpp:438-446) unless halftoning is requested.
/// pdfium's geometric force-bilinear rule (CStretchEngine::
/// UseInterpolateBilinear, cstretchengine.cpp:127-134): bilinear unless
/// /Interpolate already set it, evaluated per stretch with the DEST rect
/// dimensions — `dest_height / 8 < src_width * src_height / dest_width`,
/// both integer divisions.
fn pdfium_forces_bilinear(dest_w: u32, dest_h: u32, src_w: u32, src_h: u32) -> bool {
    dest_w != 0
        && (dest_h as u64) / 8 < u64::from(src_w) * u64::from(src_h) / u64::from(dest_w)
}

/// One 16.16 fixed-point source weight: `(source index, weight)`.
type StretchWeight = (usize, u32);

/// pdfium's `CStretchEngine::WeightTable` weights for one axis: an
/// area-average (box) filter over the destination pixel's source footprint
/// when minifying, nearest sampling at the destination pixel centre when
/// magnifying, or a two-tap bilinear sample at the interpolation point when
/// `/Interpolate` is set.  Weights use 16.16 fixed point with pdfium's
/// rounding-error redistribution so each row sums to exactly `1 << 16`.
#[cfg(test)]
fn stretch_weights(dest_len: usize, src_len: usize) -> Vec<Vec<StretchWeight>> {
    stretch_weights_with(dest_len, src_len, false)
}

fn stretch_weights_with(
    dest_len: usize,
    src_len: usize,
    interpolate: bool,
) -> Vec<Vec<StretchWeight>> {
    const ONE: i64 = 1 << 16;
    let scale = src_len as f64 / dest_len as f64;
    let mut table = Vec::with_capacity(dest_len);
    for dp in 0..dest_len {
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
) -> Arc<StretchTable> {
    let key = (dest_len, src_len, interpolate);
    STRETCH_WEIGHTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(weights) = cache.get(&key) {
            return Arc::clone(weights);
        }
        if cache.len() >= STRETCH_WEIGHT_CACHE {
            cache.clear();
        }
        let taps = stretch_weights_with(dest_len, src_len, interpolate);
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
        weights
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

fn pdfium_stretch(
    pixmap: PixmapRef,
    dest_w: u32,
    dest_h: u32,
    interpolate: bool,
) -> Option<Pixmap> {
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
    let src = pixmap.data();
    let src_stride = pixmap.width() as usize * 4;
    let weights_y = stretch_weights_cached(dest_h as usize, src_h, interpolate);
    let weights_x = stretch_weights_cached(dest_w as usize, src_w, interpolate);
    // Nearest-neighbour magnification has one exact tap per axis; copy the
    // source pixels directly instead of running two weighted passes.
    if weights_y.nearest && weights_x.nearest {
        let mut out = Pixmap::new(dest_w, dest_h)?;
        let out_data = out.data_mut();
        let out_stride = dest_w as usize * 4;
        let x_indices = &weights_x.indices;
        for (dy, &sy) in weights_y.indices.iter().enumerate() {
            let source_row = sy as usize * src_stride;
            let out_row = dy * out_stride;
            let out_row = &mut out_data[out_row..out_row + out_stride];
            for (dst, &sx) in out_row.chunks_exact_mut(4).zip(x_indices.iter()) {
                let source = source_row + sx as usize * 4;
                dst.copy_from_slice(&src[source..source + 4]);
            }
        }
        return Some(out);
    }
    // Vertical pass into an intermediate buffer at source width.  The common
    // area-average filters are 1-4 taps; keeping them in registers avoids a
    // read/write of the u32 accumulator row for every destination row and
    // lets the simple tap loops vectorise.
    let mut intermediate = take_stretch_scratch(dest_h as usize * src_w * 4);
    let mut acc: Vec<u32> = Vec::new();
    for (dy, weights) in weights_y.taps.iter().enumerate() {
        let out = &mut intermediate[dy * src_w * 4..(dy + 1) * src_w * 4];
        let row = |sy: usize| &src[sy * src_stride..(sy + 1) * src_stride];
        match weights.as_slice() {
            [(sy0, w0)] => {
                let row0 = row(*sy0);
                for (dst, &byte) in out.iter_mut().zip(row0.iter()) {
                    *dst = ((*w0 * u32::from(byte)) >> 16) as u8;
                }
            }
            [(sy0, w0), (sy1, w1)] => {
                let row0 = row(*sy0);
                let row1 = row(*sy1);
                for ((dst, &b0), &b1) in out.iter_mut().zip(row0.iter()).zip(row1.iter()) {
                    let cell = *w0 * u32::from(b0) + *w1 * u32::from(b1);
                    *dst = (cell >> 16) as u8;
                }
            }
            [(sy0, w0), (sy1, w1), (sy2, w2)] => {
                let row0 = row(*sy0);
                let row1 = row(*sy1);
                let row2 = row(*sy2);
                for (((dst, &b0), &b1), &b2) in out
                    .iter_mut()
                    .zip(row0.iter())
                    .zip(row1.iter())
                    .zip(row2.iter())
                {
                    let cell =
                        *w0 * u32::from(b0) + *w1 * u32::from(b1) + *w2 * u32::from(b2);
                    *dst = (cell >> 16) as u8;
                }
            }
            [(sy0, w0), (sy1, w1), (sy2, w2), (sy3, w3)] => {
                let row0 = row(*sy0);
                let row1 = row(*sy1);
                let row2 = row(*sy2);
                let row3 = row(*sy3);
                for ((((dst, &b0), &b1), &b2), &b3) in out
                    .iter_mut()
                    .zip(row0.iter())
                    .zip(row1.iter())
                    .zip(row2.iter())
                    .zip(row3.iter())
                {
                    let cell = *w0 * u32::from(b0)
                        + *w1 * u32::from(b1)
                        + *w2 * u32::from(b2)
                        + *w3 * u32::from(b3);
                    *dst = (cell >> 16) as u8;
                }
            }
            _ => {
                let stride4 = src_w * 4;
                if acc.len() != stride4 {
                    acc.resize(stride4, 0);
                }
                acc.fill(0);
                for &(sy, weight) in weights {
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
    // Horizontal pass into the destination pixmap.
    let mut out = match Pixmap::new(dest_w, dest_h) {
        Some(out) => out,
        None => {
            release_stretch_scratch(intermediate);
            return None;
        }
    };
    let out_data = out.data_mut();
    let out_stride = dest_w as usize * 4;
    for dy in 0..dest_h as usize {
        let row = &intermediate[dy * src_w * 4..(dy + 1) * src_w * 4];
        let out_row = &mut out_data[dy * out_stride..(dy + 1) * out_stride];
        for (dx, weights) in weights_x.taps.iter().enumerate() {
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
                        let cell =
                            *w0 * u32::from(source0[c]) + *w1 * u32::from(source1[c]);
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
    release_stretch_scratch(intermediate);
    Some(out)
}

/// Convert a rendered luminosity soft-mask group to an 8-bpp mask with
/// pdfium's Rec.601 byte weights, `(30R + 59G + 11B) / 100`
/// (`FXRGB2GRAY`, core/fxge/dib/fx_dib.h:210).  The mask buffer starts as an
/// opaque /BC backdrop (default black), so the channels are already the
/// composited colour and no unpremultiply is needed.
fn luminance_mask(pixmap: PixmapRef) -> Option<Mask> {
    let mut mask = Mask::new(pixmap.width(), pixmap.height())?;
    let (pixels, _) = pixmap.data().as_chunks::<4>();
    for (value, pixel) in mask.data_mut().iter_mut().zip(pixels) {
        let weighted =
            30 * u32::from(pixel[0]) + 59 * u32::from(pixel[1]) + 11 * u32::from(pixel[2]);
        *value = (weighted / 100) as u8;
    }
    Some(mask)
}

fn blend_mode(mode: crate::BlendMode) -> tiny_skia::BlendMode {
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
struct ImageCacheKey {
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

struct ImageCacheEntry {
    pixmap: Arc<Pixmap>,
    /// The source buffer the key's pointer refers to.  Addresses are reused
    /// after a document is dropped, so a hit is only valid while this weak
    /// reference still upgrades; otherwise a new image at the same address
    /// would receive the old pixels.
    data: std::sync::Weak<Vec<u8>>,
}

#[derive(Default)]
struct ImageCache {
    entries: HashMap<ImageCacheKey, ImageCacheEntry, FastBuildHasher>,
    order: VecDeque<ImageCacheKey>,
    bytes: usize,
}

/// Bounded decoded-image cache.  Tiling re-walks the display list once per
/// tile, so without this a full-page photo would be decoded for every tile.
/// Default decoded-image budget; JS can change it via
/// `TorcularDocument.setCacheLimits({imageBytes})`.
const IMAGE_CACHE_BUDGET_DEFAULT: usize = 64 * 1024 * 1024;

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
    /// box-downsampled to it right after decoding.  Thumbnail rendering
    /// sets this: a 4000x3000 photograph decodes to 48 MB only to be drawn
    /// into a 100-pixel sidebar tile otherwise.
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
pub fn with_image_decode_cap<T>(max_dimension: Option<u32>, f: impl FnOnce() -> T) -> T {
    IMAGE_DECODE_CAP.with(|slot| {
        let previous = slot.replace(max_dimension);
        let result = f();
        slot.set(previous);
        result
    })
}

fn image_decode_cap() -> Option<u32> {
    IMAGE_DECODE_CAP.with(Cell::get)
}

/// Box-downsamples `pixmap` so its largest dimension is `cap`, preserving
/// the aspect ratio.  The data is premultiplied, so averaging the channels
/// linearly is the correct blend.
fn downsample_pixmap(pixmap: &Pixmap, cap: u32) -> Option<Pixmap> {
    let (width, height) = (pixmap.width(), pixmap.height());
    let scale = width.max(height) as f64 / f64::from(cap);
    let target_w = ((f64::from(width) / scale).round() as u32).clamp(1, width);
    let target_h = ((f64::from(height) / scale).round() as u32).clamp(1, height);
    let source = pixmap.data();
    let source_w = width as usize;
    let mut out = Vec::with_capacity(target_w as usize * target_h as usize * 4);
    for ty in 0..target_h as usize {
        let y0 = ty as u64 * height as u64 / target_h as u64;
        let y1 = ((ty as u64 + 1) * height as u64 / target_h as u64).max(y0 + 1);
        for tx in 0..target_w as usize {
            let x0 = tx as u64 * width as u64 / target_w as u64;
            let x1 = ((tx as u64 + 1) * width as u64 / target_w as u64).max(x0 + 1);
            let mut sums = [0u64; 4];
            for y in y0..y1 {
                let row = y as usize * source_w * 4;
                for x in x0..x1 {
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

fn arc_addr<T>(value: Option<&Arc<T>>) -> usize {
    value.map_or(0, |value| Arc::as_ptr(value) as *const () as usize)
}

fn image_cache_key(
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
        } => (u32::from(k as u16) << 17)
            | (u32::from(columns) << 1)
            | u32::from(black_is_1),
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

fn decode_image_for_pass(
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
            if image.color_space == ImageColorSpace::Indexed
                && image.cmyk_palette.is_some() =>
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
fn ink_group_sample(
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
fn ink_group_sample_f32(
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
fn ink_link_sample_f32(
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
    crate::cmyk_icc::CmykIccTransform::link_f32_with_policy(
        source, dest, &components, intent, bpc,
    )
}

/// Maps a CMYK tint from a source profile into the group's CMYK space.  No
/// source profile, no destination, or the same profile means the tint is
/// already in the group's space; a destination without a B2A table is not a
/// usable space for this image, so the caller rejects the pass.
fn ink_link_sample(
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

fn decode_image_cmyk_ink(
    image: &ImageData,
    pass: InkPass,
    dest: Option<&crate::cmyk_icc::CmykIccTransform>,
    intent: u8,
    bpc: Bpc,
) -> Option<Pixmap> {
    let matte = image.matte.as_deref().filter(|matte| matte.len() >= 4);
    let mask = if matte.is_some() {
        decode_image_mask_pixels(image)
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
            for (index, sample) in image.data[..expected].chunks_exact(4).enumerate() {
                let mut components = [0.0f32; 4];
                for (channel, value) in components.iter_mut().enumerate() {
                    *value = decoded_fraction(image, channel, u32::from(sample[channel]), 255);
                }
                if let Some(matte) = matte {
                    let alpha = mask_alpha(mask.as_ref(), index % width, index / width, width, height);
                    components = unmatt(components, alpha, matte);
                }
                let Some(components) = ink_group_sample(image, components, dest, intent, bpc)
                else {
                    return None;
                };
                push_ink_pixel(&mut rgba, pass, components);
            }
            (width, height)
        }
        ImageFilter::Dct => {
            let cap = image_decode_cap();
            let (pixels, width, height, format) =
                decode_jpeg(image.data.as_slice(), cap, image.lab).or_else(|| {
                    let width = u16::try_from(image.width).ok()?;
                    let height = u16::try_from(image.height).ok()?;
                    let patched = patch_jpeg_dimensions(image.data.as_slice(), width, height)?;
                    decode_jpeg(&patched, cap, image.lab)
                })?;
            if format != jpeg_decoder::PixelFormat::CMYK32 {
                return None;
            }
            let adobe = jpeg_has_adobe_marker(image.data.as_slice());
            let width = width as usize;
            let height = height as usize;
            rgba.reserve(pixels.len());
            for (index, pixel) in pixels.chunks_exact(4).enumerate() {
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
                    let alpha = mask_alpha(mask.as_ref(), index % width, index / width, width, height);
                    components = unmatt(components, alpha, matte);
                }
                let Some(components) = ink_group_sample(image, components, dest, intent, bpc)
                else {
                    return None;
                };
                push_ink_pixel(&mut rgba, pass, components);
            }
            (width, height)
        }
        ImageFilter::Jpx => {
            let settings = hayro_jpeg2000::DecodeSettings::default();
            let jpx = hayro_jpeg2000::Image::new(image.data.as_slice(), &settings).ok()?;
            if jpx.has_alpha() || jpx.color_space().num_channels() != 4 {
                return None;
            }
            let width = jpx.width() as usize;
            let height = jpx.height() as usize;
            let mut context = hayro_jpeg2000::DecoderContext::default();
            let decoded = jpx.decode(&mut context).ok()?;
            // A >8-bit codestream feeds the ink group as f32 fractions.  With
            // no link the tints keep the codestream's precision all the way to
            // the ink byte, instead of the extra bits an 8-bit view rounds off.
            let wide = decoded.components().iter().any(|c| c.bit_depth() > 8);
            if wide {
                let samples = decoded.data_u16();
                if width == 0 || height == 0 || samples.len() < width * height * 4 {
                    return None;
                }
                for (index, pixel) in samples.chunks_exact(4).enumerate() {
                    let mut components = [
                        f32::from(pixel[0]) / 65535.0,
                        f32::from(pixel[1]) / 65535.0,
                        f32::from(pixel[2]) / 65535.0,
                        f32::from(pixel[3]) / 65535.0,
                    ];
                    if let Some(matte) = matte {
                        let alpha =
                            mask_alpha(mask.as_ref(), index % width, index / width, width, height);
                        components = unmatt(components, alpha, matte);
                    }
                    let Some(components) =
                        ink_group_sample_f32(image, components, dest, intent, bpc)
                    else {
                        return None;
                    };
                    push_ink_pixel(&mut rgba, pass, components);
                }
                (width, height)
            } else {
                let samples = decoded.data_u8();
                if width == 0 || height == 0 || samples.len() < width * height * 4 {
                    return None;
                }
                for (index, pixel) in samples.chunks_exact(4).enumerate() {
                    let mut components = [
                        f32::from(pixel[0]) / 255.0,
                        f32::from(pixel[1]) / 255.0,
                        f32::from(pixel[2]) / 255.0,
                        f32::from(pixel[3]) / 255.0,
                    ];
                    if let Some(matte) = matte {
                        let alpha =
                            mask_alpha(mask.as_ref(), index % width, index / width, width, height);
                        components = unmatt(components, alpha, matte);
                    }
                    let Some(components) = ink_group_sample(image, components, dest, intent, bpc)
                    else {
                        return None;
                    };
                    push_ink_pixel(&mut rgba, pass, components);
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
fn decode_indexed_cmyk_ink(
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
    let mut rgba = Vec::with_capacity(expected * 4);
    for sample in &image.data[..expected] {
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
    let size = IntSize::from_wh(width as u32, height as u32)?;
    let pixmap = Pixmap::from_vec(rgba, size)?;
    if let Some(cap) = image_decode_cap() {
        if width.max(height) > cap as usize {
            return downsample_pixmap(&pixmap, cap);
        }
    }
    Some(pixmap)
}

fn mask_alpha(mask: Option<&Pixmap>, x: usize, y: usize, width: usize, height: usize) -> f32 {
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

fn unmatt(components: [f32; 4], alpha: f32, matte: &[f32]) -> [f32; 4] {
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    let mut out = [0.0f32; 4];
    for (index, value) in out.iter_mut().enumerate() {
        *value = ((components[index] - (1.0 - alpha) * matte[index]) / alpha).clamp(0.0, 1.0);
    }
    out
}

fn push_ink_pixel(rgba: &mut Vec<u8>, pass: InkPass, components: [f32; 4]) {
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

fn decode_image_cached(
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
/// the host allocator allows; the bounded-memory reader skips them — the
/// drawn page shows white where the image would be.
pub const IMAGE_DECODE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

/// Pixel-area cap: 64M pixels, i.e. exactly the RGBA size of
/// [`IMAGE_DECODE_BUDGET_BYTES`].  jpeg-decoder has no scaled IDCT, so a
/// hi-res scan (bug_898443's 5100x6600 RGB page image) has to be decoded
/// whole; capping at 32M dropped that page to white even though pdfium and
/// the checked-in golden draw it.  The byte budget remains the primary
/// guard; this cap only bounds decoder transients for wide component
/// formats (CMYK32 doubles the transient).
pub const IMAGE_DECODE_MAX_PIXELS: u64 = 64 << 20;

static OVERSIZED_IMAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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

fn image_decode_over_budget(bytes: u64, pixels: u64) -> bool {
    let over = bytes > IMAGE_DECODE_BUDGET_BYTES || pixels > IMAGE_DECODE_MAX_PIXELS;
    if over {
        OVERSIZED_IMAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    over
}

/// The declared component count of the base image — the /Matte validity
/// gate compares the matte array length against this (pdfium
/// CPDF_DIB::StartLoadMask, cpdf_dib.cpp:880: `pMatte->size() == components_`).
fn image_component_count(image: &ImageData) -> usize {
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
fn decode_image_base(image: &ImageData, intent: u8, bpc: Bpc) -> Option<Pixmap> {
    let bytes = u64::from(image.width) * u64::from(image.height) * 4;
    let pixels = u64::from(image.width) * u64::from(image.height);
    if image_decode_over_budget(bytes, pixels) {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba(image, intent, bpc)?;
    // Decoders emit straight alpha; fold it like decode_image does.  Most
    // images have no alpha source at all, so skip scanning the whole buffer
    // when the colour decoder is known to produce alpha 255.
    let may_have_alpha = image.image_mask
        || image.mask_ranges.is_some()
        || matches!(image.filter, ImageFilter::Jpx);
    if may_have_alpha {
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let alpha = pixel[3] as u16;
            if alpha != 255 {
                for channel in &mut pixel[..3] {
                    *channel = (u16::from(*channel) * alpha / 255) as u8;
                }
            }
        }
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

/// The /SMask as an opaque gray pixmap (the mask renderer stretches it
/// like an image and the composite reads its red channel as the alpha).
fn decode_image_mask_pixels(image: &ImageData) -> Option<Pixmap> {
    let smask = image.smask.as_ref()?;
    let bytes = u64::from(smask.width) * u64::from(smask.height) * 4;
    let pixels = u64::from(smask.width) * u64::from(smask.height);
    if image_decode_over_budget(bytes, pixels) {
        return None;
    }
    let (width, height, mut rgba) = decode_image_rgba(smask, 0, Bpc::Off)?;
    for pixel in rgba.as_chunks_mut::<4>().0 {
        // Gray decoders fill rgb equally; force full opacity so the mask
        // byte rides unchanged through the stretch.
        pixel[3] = 255;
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

/// Renders a masked image into a device-space layer of its own and knocks
/// the mask into the alpha with DestinationIn.  Returns the layer and its
/// top-left corner, or None when the image has no mask or the quad misses
/// the canvas.  Destination-resolution masking is what pdf.js does with
/// destination-in on an offscreen canvas.
fn masked_layer(
    canvas: &tiny_skia::PixmapMut<'_>,
    base: tiny_skia::PixmapRef<'_>,
    image: &ImageData,
    image_transform: Transform,
) -> Option<(i32, i32, Pixmap)> {
    if image.smask.is_none() && image.mask_image.is_none() {
        return None;
    }
    let mask = mask_alpha_pixmap(image)?;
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
    let max_x = corners.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
    let min_y = corners.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let max_y = corners.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
    let left = min_x.floor().max(0.0);
    let top = min_y.floor().max(0.0);
    let right = max_x.ceil().min(canvas.width() as f32);
    let bottom = max_y.ceil().min(canvas.height() as f32);
    if right <= left || bottom <= top {
        return None;
    }
    let width = (right - left) as u32;
    let height = (bottom - top) as u32;
    let mut layer = Pixmap::new(width, height)?;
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
    Some((left as i32, top as i32, layer))
}

/// The image's mask as an alpha-only pixmap: DestinationIn reads the source
/// alpha, so an /SMask's gray and a /Mask's polarity both ride there.
fn mask_alpha_pixmap(image: &ImageData) -> Option<Pixmap> {
    let mut pixmap = if image.smask.is_some() {
        decode_image_mask_pixels(image)?
    } else {
        decode_stencil_pixels(image.mask_image.as_ref()?)?
    };
    for pixel in pixmap.data_mut().as_chunks_mut::<4>().0 {
        let alpha = if image.smask.is_some() { pixel[0] } else { pixel[3] };
        pixel[0] = 0;
        pixel[1] = 0;
        pixel[2] = 0;
        pixel[3] = alpha;
    }
    Some(pixmap)
}

/// Multiplies a premultiplied RGBA pixmap by its /SMask at source
/// resolution.  The mask sample is the gray the decoder wrote into rgb
/// (decode_image_mask_pixels forces alpha to 255).  Returns None when there
/// is no mask or the mask grid differs, where the caller keeps the unmasked
/// pixels.
fn apply_source_smask(base: &Pixmap, image: &ImageData) -> Option<Pixmap> {
    let mask = decode_image_mask_pixels(image)?;
    if mask.width() != base.width() || mask.height() != base.height() {
        return None;
    }
    let mut out = base.clone();
    for (dst, src) in out
        .data_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(mask.data().as_chunks::<4>().0)
    {
        let factor = f32::from(src[0]) / 255.0;
        for channel in dst.iter_mut() {
            *channel = (f32::from(*channel) * factor).round() as u8;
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
fn draw_smask_image_exact(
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
    let (mask_pixels, mask_source) = if image.smask.is_some() {
        (
            decode_image_mask_pixels(image),
            MaskSource::Luminosity,
        )
    } else {
        (
            image
                .mask_image
                .as_ref()
                .and_then(|stencil| decode_stencil_pixels(stencil)),
            MaskSource::Stencil,
        )
    };
    let Some(mask_pixels) = mask_pixels else {
        return false;
    };
    let stretch = |pixmap: &Pixmap| -> Option<Pixmap> {
        match pdfium_stretch(pixmap.as_ref(), dest_w, dest_h, interpolate) {
            Some(resampled) => Some(resampled),
            // The stretch's None is the 1:1 passthrough; the caller's rect
            // is at least 1x1, so a None with mismatched sizes cannot
            // happen — clone keeps the exact pixels.
            None => {
                if pixmap.width() == dest_w && pixmap.height() == dest_h {
                    Some(pixmap.clone())
                } else {
                    None
                }
            }
        }
    };
    let Some(stretched_base) = stretch(&base) else {
        return false;
    };
    let Some(stretched_mask) = stretch(&mask_pixels) else {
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
    for (pixel, mask_pixel) in base_data.iter_mut().zip(mask_data) {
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
fn flip_transform(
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
fn decode_stencil_pixels(stencil: &ImageData) -> Option<Pixmap> {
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

fn decode_image(image: &ImageData, intent: u8, bpc: Bpc) -> Option<Pixmap> {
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
        for y in 0..height {
            let my = (y as u64 * mask_height as u64 / height as u64) as u32;
            for x in 0..width {
                let mx = (x as u64 * mask_width as u64 / width as u64) as u32;
                let mask_index = (my as usize * mask_width as usize + mx as usize) * 4;
                let alpha = mask[mask_index] as u32;
                let index = (y as usize * width as usize + x as usize) * 4;
                rgba[index + 3] = ((rgba[index + 3] as u32 * alpha) / 255) as u8;
            }
        }
    } else if let Some(stencil) = &image.mask_image {
        // A /Mask stencil: the decoded alpha already encodes the stencil
        // polarity (a 0 sample paints).
        let (mask_width, mask_height, mask) = decode_image_rgba(stencil, intent, bpc)?;
        for y in 0..height {
            let my = (y as u64 * mask_height as u64 / height as u64) as u32;
            for x in 0..width {
                let mx = (x as u64 * mask_width as u64 / width as u64) as u32;
                let mask_index = (my as usize * mask_width as usize + mx as usize) * 4;
                let alpha = mask[mask_index + 3] as u32;
                let index = (y as usize * width as usize + x as usize) * 4;
                rgba[index + 3] = ((rgba[index + 3] as u32 * alpha) / 255) as u8;
            }
        }
    }
    if let Some(matte) = &image.matte {
        // The `/SMask /Matte` colour is in the parent image's colour space
        // and the decoded samples are preblended with the mask alpha.  Undo
        // the preblend before tiny-skia premultiplies: pdfium
        // cpdf_imagerenderer.cpp:292-312; pdf.js image.js:737-772 (an
        // alpha of 0 is treated as white paper).
        let matte_rgb = matte_rgb(image, matte, intent, bpc);
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let alpha = u32::from(pixel[3]);
            if alpha == 0 {
                pixel[..3].copy_from_slice(&[255, 255, 255]);
                continue;
            }
            for (channel, matte) in pixel[..3].iter_mut().zip(matte_rgb) {
                let value = (f32::from(*channel) - matte) * 255.0 / alpha as f32 + matte;
                *channel = value.clamp(0.0, 255.0).round() as u8;
            }
        }
    }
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
    if may_have_alpha {
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let alpha = pixel[3] as u16;
            if alpha != 255 {
                for channel in &mut pixel[..3] {
                    *channel = (u16::from(*channel) * alpha / 255) as u8;
                }
            }
        }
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

fn decode_image_rgba(image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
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
        && !matches!(
            image.filter,
            ImageFilter::Raw | ImageFilter::Ccitt { .. }
        )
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
        for pixel in rgba.as_chunks_mut::<4>().0 {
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
            for pixel in rgba.as_chunks_mut::<4>().0 {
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
            }
        }
    }
    if image.lab && !jpx_wide {
        // 8-bit Lab samples use the default Decode ranges (L 0..100,
        // a*/b* -128..127), ISO 32000-1 Table 89.
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let lightness = f32::from(pixel[0]) / 255.0 * 100.0;
            let astar = f32::from(pixel[1]) / 255.0 * 255.0 - 128.0;
            let bstar = f32::from(pixel[2]) / 255.0 * 255.0 - 128.0;
            let rgb = crate::icc::lab_to_srgb(lightness, astar, bstar);
            pixel[0] = (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
            pixel[1] = (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
            pixel[2] = (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    // A gray image carries the profile's kTRC here.  The 16-bit raw path
    // applied it while decoding to keep the extra precision; every other
    // path (8-bit raw, DCT, JPX) applies it once, after decode.
    let gray_applied_inside =
        jpx_wide || (image.filter == ImageFilter::Raw && image.bits_per_component > 8);
    if image.color_space == ImageColorSpace::Gray && !gray_applied_inside {
        if let Some(IccProfile::Gray(profile)) = image.icc.as_deref() {
            for pixel in rgba.as_chunks_mut::<4>().0 {
                let rgb = profile.apply_with_policy(pixel[0], intent, bpc);
                pixel[..3].copy_from_slice(&rgb);
            }
        }
    }
    if !jpx_wide {
        if let Some(IccProfile::CalRgb(transform)) = image.icc.as_deref() {
            for pixel in rgba.as_chunks_mut::<4>().0 {
                let rgb = transform.apply([
                    f32::from(pixel[0]) / 255.0,
                    f32::from(pixel[1]) / 255.0,
                    f32::from(pixel[2]) / 255.0,
                ]);
                pixel[0] = (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                pixel[1] = (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                pixel[2] = (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    if let Some(IccProfile::Rgb(profile)) = image.icc.as_deref() {
        if !jpx_wide {
            for pixel in rgba.as_chunks_mut::<4>().0 {
                let rgb = profile.apply_with_policy([pixel[0], pixel[1], pixel[2]], intent, bpc);
                pixel[..3].copy_from_slice(&rgb);
            }
        }
    }
    Some((width, height, rgba))
}

/// Converts one CMYK sample to RGB.  A four-channel `/ICCBased` profile takes
/// precedence over the device conversion, matching how a three-channel
/// profile replaces the device RGB space.
fn cmyk_rgb(image: &ImageData, cmyk: [u8; 4], intent: u8, bpc: Bpc) -> [u8; 3] {
    match image.icc.as_deref() {
        Some(IccProfile::Cmyk(profile)) => profile.apply_with_policy(cmyk, intent, bpc),
        _ => crate::cmyk::to_rgb(cmyk[0], cmyk[1], cmyk[2], cmyk[3]),
    }
}

fn decode_image_rgba_inner(image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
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
fn decode_ccitt_image_rgba(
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
fn decode_ccitt_bits(
    image: &ImageData,
    k: i16,
    columns: u16,
    black_is_1: bool,
) -> Option<Vec<u8>> {
    if k >= 0 {
        return None;
    }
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
    let mut out = vec![0xffu8; row_bytes * height];
    let mut row_index = 0usize;
    let mut line = |transitions: &[u16]| {
        if row_index >= height {
            return;
        }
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
        row_index += 1;
    };
    fax::decoder::decode_g4(
        image.data.iter().copied(),
        width as u16,
        Some(height as u16),
        &mut line,
    )?;
    if black_is_1 {
        for byte in &mut out {
            *byte = !*byte;
        }
    }
    Some(out)
}

/// Clears (paints) the bits in `start..end` of one 1-bit row.
fn clear_row_bits(row: &mut [u8], start: usize, end: usize) {
    for x in start..end {
        if let Some(byte) = row.get_mut(x / 8) {
            *byte &= !(0x80 >> (x % 8));
        }
    }
}

fn decode_jpeg(
    data: &[u8],
    cap: Option<u32>,
    raw_components: bool,
) -> Option<(Vec<u8>, u16, u16, jpeg_decoder::PixelFormat)> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
    if raw_components {
        // A Lab image stores L/a/b in the three JPEG components; converting
        // them as YCbCr would corrupt the samples before the Lab transform.
        // pdfium keeps the raw components for a non-RGB colour space.
        // RGB is the decoder's raw-component copy path; None panics for a
        // three-component JPEG in jpeg-decoder 0.3.
        decoder.set_color_transform(jpeg_decoder::ColorTransform::RGB);
    }
    // Thumbnail paths set a decode cap; request it as the target size so
    // the decoder picks the coarsest IDCT scale (1/1..1/8, libjpeg-style)
    // whose output still covers the cap — the 48 MB transient of a
    // 4000x3000 photograph collapses to the 1/4 or 1/8 coefficient set.
    if let Some(cap) = cap {
        let _ = decoder.scale(u16::try_from(cap).unwrap_or(u16::MAX), u16::try_from(cap).unwrap_or(u16::MAX));
    }
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    Some((pixels, info.width, info.height, info.pixel_format))
}

/// Some writers leave a bogus 65535 height in the JPEG SOF while the PDF
/// image dictionary states the real dimensions.  libjpeg clamps to the
/// declared size; `jpeg-decoder` rejects the stream.  Rewrite the SOF
/// dimensions and retry, matching pdfium's recovery path.
fn patch_jpeg_dimensions(data: &[u8], width: u16, height: u16) -> Option<Vec<u8>> {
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
fn jpeg_has_adobe_marker(data: &[u8]) -> bool {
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

fn decode_dct_image_rgba(image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
    let cap = image_decode_cap();
    let (pixels, width, height, pixel_format) = decode_jpeg(image.data.as_slice(), cap, image.lab)
        .or_else(|| {
            let width = u16::try_from(image.width).ok()?;
            let height = u16::try_from(image.height).ok()?;
            let patched = patch_jpeg_dimensions(image.data.as_slice(), width, height)?;
            decode_jpeg(&patched, cap, image.lab)
        })?;
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    match pixel_format {
        jpeg_decoder::PixelFormat::L8 => {
            for value in pixels {
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
        jpeg_decoder::PixelFormat::RGB24 => {
            let (pixels, _) = pixels.as_chunks::<3>();
            for pixel in pixels {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            // Adobe CMYK JPEGs store the samples inverted (libjpeg flips them
            // when it writes JCS_CMYK; pdfium's scanline decoder relies on
            // that, libjpeg_scanline_decoder.cpp:119).  jpeg-decoder returns
            // the raw bytes on the ColorTransform::RGB path we use, so undo
            // the inversion here before the CMYK -> RGB conversion.
            let adobe = jpeg_has_adobe_marker(image.data.as_slice());
            let (pixels, _) = pixels.as_chunks::<4>();
            for pixel in pixels {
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
        jpeg_decoder::PixelFormat::L16 => return None,
    }
    Some((u32::from(width), u32::from(height), rgba))
}

fn decode_jbig2_image_rgba(
    image: &ImageData,
    globals_data: Option<&[u8]>,
) -> Option<(u32, u32, Vec<u8>)> {
    struct GrayDecoder {
        data: Vec<u8>,
        position: usize,
    }

    impl hayro_jbig2::Decoder for GrayDecoder {
        fn push_pixel(&mut self, black: bool) {
            if let Some(slot) = self.data.get_mut(self.position) {
                *slot = if black { 0 } else { 255 };
            }
            self.position += 1;
        }

        fn push_pixel_chunk(&mut self, black: bool, chunk_count: u32) {
            let count = chunk_count as usize * 8;
            let start = self.position.min(self.data.len());
            let end = self.position.saturating_add(count).min(self.data.len());
            self.data[start..end].fill(if black { 0 } else { 255 });
            self.position += count;
        }

        fn next_line(&mut self) {}
    }

    let settings = hayro_jbig2::DecodeSettings::default();
    let globals = match globals_data {
        Some(data) => Some(hayro_jbig2::Globals::new(data, &settings).ok()?),
        None => None,
    };
    let page =
        hayro_jbig2::Page::new_embedded_with_size(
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
    let mut decoder = GrayDecoder {
        data: vec![255; width as usize * height as usize],
        position: 0,
    };
    page.decode(&mut decoder).ok()?;
    let mut rgba = Vec::with_capacity(decoder.data.len() * 4);
    for value in decoder.data {
        rgba.extend_from_slice(&[value, value, value, 255]);
    }
    Some((width, height, rgba))
}

/// The component precision declared by a JPX codestream's SIZ marker.  PDF
/// leaves `/BitsPerComponent` optional for JPX (ISO 32000-1 Table 89), so the
/// codestream, not the image dictionary, says how many bits the samples carry.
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
fn jpx_wide_colour(image: &ImageData, deep: bool) -> bool {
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
fn jpx_is_wide(image: &ImageData) -> bool {
    image.filter == ImageFilter::Jpx
        && jpx_original_bit_depth(image.data.as_slice()).is_some_and(|bits| bits > 8)
        && jpx_wide_colour(image, true)
}

fn decode_jpx_image_rgba(image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(image.data.as_slice(), &settings).ok()?;
    let width = jpx.width();
    let height = jpx.height();
    let components = jpx.color_space().num_channels() as usize;
    let has_alpha = jpx.has_alpha();
    let channels = components + usize::from(has_alpha);
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).ok()?;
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
        for pixel in samples.chunks_exact(channels) {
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
        return Some((width, height, rgba));
    }
    let samples = decoded.data_u8();
    if width == 0 || height == 0 || samples.len() < width as usize * height as usize * channels {
        return None;
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for pixel in samples.chunks_exact(channels) {
        let color = match components {
            1 => [pixel[0], pixel[0], pixel[0]],
            4 => cmyk_rgb(image, [pixel[0], pixel[1], pixel[2], pixel[3]], intent, bpc),
            _ => [pixel[0], pixel[1], pixel[2]],
        };
        let alpha = if has_alpha { pixel[components] } else { 255 };
        rgba.extend_from_slice(&[color[0], color[1], color[2], alpha]);
    }
    Some((width, height, rgba))
}

/// Convert `/SMask /Matte` components (in the parent image's colour space)
/// to the RGB triple the unpremultiply formula works in.
fn matte_rgb(image: &ImageData, matte: &[f32], intent: u8, bpc: Bpc) -> [f32; 3] {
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
fn decode_bounds(image: &ImageData, component: usize, maximum: u32) -> (f32, f32) {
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

fn decoded_fraction(image: &ImageData, component: usize, sample: u32, maximum: u32) -> f32 {
    let (minimum, maximum_value) = decode_bounds(image, component, maximum);
    let raw = if maximum == 0 {
        0.0
    } else {
        sample as f32 / maximum as f32
    };
    (minimum + raw * (maximum_value - minimum)).clamp(0.0, 1.0)
}

fn decoded_index(image: &ImageData, sample: u32, maximum: u32, palette_len: usize) -> usize {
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
fn indexed_rgb(image: &ImageData, index: usize, intent: u8, bpc: Bpc) -> [u8; 3] {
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

fn decode_raw_image_rgba(image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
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
        if y & 31 == 0 && render_cancelled() {
            return None;
        }
        let row_start = y * row_bytes * 8;
        for x in 0..width {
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
                    let rgba_values = components.map(|value| {
                        (value * 255.0).round().clamp(0.0, 255.0) as u8
                    });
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
    Some((width as u32, height as u32, rgba))
}

/// 8-bit raw images are the common case (Flate RGB/gray slides, PNG-style
/// samples).  The generic decoder extracts every sample bit-by-bit and
/// re-evaluates `/Decode` per pixel; this path reads bytes directly and
/// precomputes the 256-entry sample and alpha maps.
fn decode_raw_image_rgba_8(
    image: &ImageData,
    width: usize,
    height: usize,
    components: usize,
    intent: u8,
    bpc: Bpc,
) -> Option<(u32, u32, Vec<u8>)> {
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
                for (pixel, sample) in pixels.iter_mut().zip(samples.chunks_exact(3)) {
                    *pixel = [sample[0], sample[1], sample[2], 255];
                }
            }
            ImageColorSpace::Gray => {
                for (pixel, &value) in pixels.iter_mut().zip(samples.iter()) {
                    *pixel = [value, value, value, 255];
                }
            }
            ImageColorSpace::Cmyk => {
                for (pixel, sample) in pixels.iter_mut().zip(samples.chunks_exact(4)) {
                    let rgb = cmyk_rgb(
                        image,
                        [sample[0], sample[1], sample[2], sample[3]],
                        intent,
                        bpc,
                    );
                    *pixel = [rgb[0], rgb[1], rgb[2], 255];
                }
            }
            ImageColorSpace::Indexed => {
                let palette_len = image.palette.as_deref().map_or(1, Vec::len);
                if width * height > 256 && palette_len > 0 && palette_len <= 256 {
                    let mut lut = [[0u8; 3]; 256];
                    for (index, entry) in lut.iter_mut().enumerate() {
                        *entry = indexed_rgb(image, index, intent, bpc);
                    }
                    for (pixel, &sample) in pixels.iter_mut().zip(samples.iter()) {
                        let entry = lut[usize::from(sample)];
                        *pixel = [entry[0], entry[1], entry[2], 255];
                    }
                } else {
                    for (pixel, &sample) in pixels.iter_mut().zip(samples.iter()) {
                        let entry = indexed_rgb(image, usize::from(sample), intent, bpc);
                        *pixel = [entry[0], entry[1], entry[2], 255];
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
        if y & 31 == 0 && render_cancelled() {
            return None;
        }
        let row_start = y * row_bytes;
        let row = &image.data[row_start..row_start + row_bytes];
        for x in 0..width {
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
    Some((width as u32, height as u32, rgba))
}

/// Whether an op subtree contains an image carrying its own `/SMask`, which
/// suppresses the graphics-state soft mask for that object (pdfium
/// `cpdf_renderstatus.cpp:681-688`).  Transparency groups are not descended
/// into: the mask applies to the group as one object, so an image inside a
/// form cannot suppress it.
fn contains_exempt_image(ops: &[DrawOp]) -> bool {
    ops.iter().any(|op| match op {
        DrawOp::Image { image, .. } => image.smask.is_some(),
        DrawOp::Clip { ops, .. } => contains_exempt_image(ops),
        _ => false,
    })
}

/// One z-ordered piece of a soft-masked span.
enum SoftMaskPiece {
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
fn split_soft_masked_ops(ops: &[DrawOp]) -> Vec<SoftMaskPiece> {
    fn flush(pieces: &mut Vec<SoftMaskPiece>, masked: &mut Vec<DrawOp>) {
        if !masked.is_empty() {
            pieces.push(SoftMaskPiece::Masked(std::mem::take(masked)));
        }
    }
    let mut pieces = Vec::new();
    let mut masked: Vec<DrawOp> = Vec::new();
    for op in ops {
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
fn coverage_op(op: &DrawOp) -> DrawOp {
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
fn image_device_transform(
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

fn take_mask_scratch(width: u32, height: u32) -> Option<Mask> {
    let len = (width as usize).checked_mul(height as usize)?;
    let mut data = MASK_SCRATCH
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    data.resize(len, 0);
    data.fill(0);
    let size = IntSize::from_wh(width, height)?;
    Mask::from_vec(data, size)
}

fn return_mask_scratch(mask: Mask) {
    let data = mask.take();
    if data.capacity() > 256 * 1024 {
        return;
    }
    MASK_SCRATCH.with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.len() < 8 {
            pool.push(data);
        }
    });
}

fn take_clip_buffers(width: u32, height: u32) -> Option<(Pixmap, Mask)> {
    let pixels = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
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

fn return_clip_buffers(pixmap_data: Vec<u8>, mask_data: Vec<u8>) {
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

fn single_normal_leaf(ops: &[DrawOp]) -> bool {
    fn leaves(ops: &[DrawOp]) -> Option<usize> {
        let mut count = 0usize;
        for op in ops {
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
                    if *blend != crate::BlendMode::Normal
                        || (fill.is_some() && stroke.is_some())
                    {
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

fn clip_device_bounds(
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

fn clip_device_rect(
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
fn snapped_fill_rect(segments: &[PathSegment], transform: Transform) -> Option<tiny_skia::Rect> {
    let device = |point: Point| {
        let mut mapped = tiny_skia::Point::from_xy(points(point).0, points(point).1);
        transform.map_point(&mut mapped);
        (mapped.x, mapped.y)
    };
    let mut corners: Vec<(f32, f32)> = Vec::with_capacity(5);
    let mut closed = false;
    for segment in segments {
        match segment {
            PathSegment::MoveTo(point) => {
                if !corners.is_empty() || closed {
                    return None;
                }
                corners.push(device(*point));
            }
            PathSegment::LineTo(point) => {
                if corners.is_empty() || closed {
                    return None;
                }
                corners.push(device(*point));
            }
            PathSegment::CubicTo { .. } => return None,
            PathSegment::Close => {
                if closed || corners.is_empty() {
                    return None;
                }
                closed = true;
            }
        }
    }
    // An explicit closing line adds a fifth corner equal to the first.
    if corners.len() == 5 && corners[4] == corners[0] {
        corners.pop();
    }
    if corners.len() != 4 {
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
fn is_axis_aligned_rectangle(segments: &crate::ClipPath, bbox: Rect) -> bool {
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
/// nothing beyond +-1e6 points can land on a tile anyway — the visible
/// result of dropping the segment is a no-op, matching pdfium's skip of
/// degenerate geometry.
const MAX_RASTER_COORD: f32 = 1.0e6;

fn raster_safe(point: Point) -> bool {
    let (x, y) = points(point);
    x.is_finite() && y.is_finite() && x.abs() < MAX_RASTER_COORD && y.abs() < MAX_RASTER_COORD
}

fn build_path(segments: &[PathSegment]) -> Option<tiny_skia::Path> {
    if !segments.iter().all(|segment| match segment {
        PathSegment::MoveTo(point) | PathSegment::LineTo(point) => raster_safe(*point),
        PathSegment::CubicTo {
            control1,
            control2,
            to,
        } => raster_safe(*control1) && raster_safe(*control2) && raster_safe(*to),
        PathSegment::Close => true,
    }) {
        return None;
    }
    let mut builder = PathBuilder::new();
    let mut any = false;
    for segment in segments {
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


fn build_clip_path(segments: &crate::ClipPath) -> Option<tiny_skia::Path> {
    build_clip_path_iter(segments.iter())
}

fn build_clip_path_segments(segments: &[PathSegment<crate::ClipPoint>]) -> Option<tiny_skia::Path> {
    build_clip_path_iter(segments.iter().copied())
}

fn build_clip_path_iter(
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
    for segment in segments {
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
                builder.cubic_to(
                    control1.x,
                    control1.y,
                    control2.x,
                    control2.y,
                    to.x,
                    to.y,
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

fn clip_path_from(segments: &crate::ClipPath, bbox: Rect) -> tiny_skia::Path {
    if segments.is_empty() {
        rect_path(bbox)
    } else {
        build_clip_path(segments).unwrap_or_else(|| rect_path(bbox))
    }
}

fn rect_path(rect: Rect) -> tiny_skia::Path {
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

fn points(point: Point) -> (f32, f32) {
    (point.x as f32 / 1_000_000.0, point.y as f32 / 1_000_000.0)
}

fn color_from(rgba: [f32; 4]) -> Color {
    Color::from_rgba(rgba[0], rgba[1], rgba[2], rgba[3]).unwrap_or(Color::BLACK)
}

#[cfg(test)]
mod tests {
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
        let bytes = include_bytes!("../tests/fixtures/embedded-icc-cmyk.jp2");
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
    fn jpx_sixteen_bit_gray_samples_use_the_profile_before_quantising() {
        let bytes = include_bytes!("../tests/fixtures/embedded-icc-16bit-gray.jp2");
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

        let (width, height, rgba) =
            decode_jpx_image_rgba(&image, 0, OFF).expect("decode jpx gray 16");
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
        let bytes = include_bytes!("../tests/fixtures/embedded-icc-16bit-cmyk.jp2");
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

        let (width, height, rgba) =
            decode_jpx_image_rgba(&image, 0, OFF).expect("decode jpx cmyk 16");
        assert_eq!((width, height), (8, 8));
        let mut differs_from_eight_bit = false;
        for (index, (samples, quantised)) in wide
            .chunks_exact(4)
            .zip(narrow.chunks_exact(4))
            .enumerate()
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
        let bytes = include_bytes!("../tests/fixtures/jpx-rgb16.jp2");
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
        let bytes = include_bytes!("../tests/fixtures/jpx-rgb16-icc.jp2");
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
        let bytes = include_bytes!("../tests/fixtures/jpx-rgb16.jp2");
        let lut =
            crate::cmyk_icc::RgbLutTransform::parse(&rgb_lut_profile()).expect("parse rgb lut");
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
        let bytes = include_bytes!("../tests/fixtures/jpx-calrgb16.jp2");
        assert_eq!(
            crate::jpx_color_space(bytes),
            Some(crate::ImageColorSpace::Rgb)
        );
        let transform = crate::icc::ParametricRgb::cal_rgb(
            [0.9505, 1.0, 1.089],
            [1.0, 1.0, 1.0],
            None,
        )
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
        let bytes = include_bytes!("../tests/fixtures/jpx-rgb16.jp2");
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
        let bytes = include_bytes!("../tests/fixtures/jpx-cmyk16.jp2");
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
        if let Ok(data) =
            std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        {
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
        let bytes = include_bytes!("../tests/fixtures/jpx-cmyk16.jp2");
        let (Ok(source_data), Ok(dest_data)) = (
            std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/ps_cmyk.icc"),
            std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc"),
        ) else {
            return;
        };
        let source =
            crate::cmyk_icc::CmykIccTransform::parse(&source_data).expect("parse ps_cmyk");
        let dest =
            crate::cmyk_icc::CmykIccTransform::parse(&dest_data).expect("parse default_cmyk");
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
        let cmy =
            decode_image_for_pass(&image, Some(InkPass::Cmy), 0, OFF).expect("group cmy pass");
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
            let linked =
                crate::cmyk_icc::CmykIccTransform::link_f32_with_policy(
                    &source, &dest, &fractions, 0, OFF,
                )
                .expect("f32 link");
            let want = [0usize, 1, 2].map(|channel| ((1.0 - linked[channel]) * 255.0).round() as u8);
            assert_eq!(&cmy.data()[index * 4..index * 4 + 3], &want, "pixel {index}");
            let quantised = [
                narrow[index * 4],
                narrow[index * 4 + 1],
                narrow[index * 4 + 2],
                narrow[index * 4 + 3],
            ];
            let old = crate::cmyk_icc::CmykIccTransform::link_with_policy(
                &source, &dest, quantised, 0, OFF,
            )
            .expect("u8 link");
            let old = [0usize, 1, 2].map(|channel| {
                ((1.0 - f32::from(old[channel]) / 255.0) * 255.0).round() as u8
            });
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
        let profile =
            crate::cmyk_icc::CmykIccTransform::parse(&data).expect("parse default_cmyk");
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
        let Ok(source_data) =
            std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/ps_cmyk.icc")
        else {
            return;
        };
        let Ok(dest_data) =
            std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        else {
            return;
        };
        let source =
            crate::cmyk_icc::CmykIccTransform::parse(&source_data).expect("parse ps_cmyk");
        let dest =
            crate::cmyk_icc::CmykIccTransform::parse(&dest_data).expect("parse default_cmyk");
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
        let Ok(data) = std::fs::read(
            "/usr/share/ghostscript/10.06.0/iccprofiles/default_gray.icc",
        ) else {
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
            icc: Some(std::sync::Arc::new(crate::IccProfile::Gray(profile.clone()))),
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
        let transform = crate::icc::ParametricRgb::cal_rgb(
            [0.9505, 1.0, 1.089],
            [1.0, 1.0, 1.0],
            None,
        )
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
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1);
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
        assert_eq!((viewport.pixel_width(), viewport.pixel_height()), (596, 842));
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
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let hit = with_image_cache_disabled(|| decode_image_cached(&image, None, 0, OFF).expect("read"));
        assert!(Arc::ptr_eq(&cached, &hit));
        assert_eq!(image_cache_bytes(), before, "bypass read grew the cache");

        // A bypass decode of a different image does not insert.
        let other = ImageData { lab: false,
                mask_image: None,
            data: Arc::new(vec![0, 0, 255, 0, 0, 255]),
            ..image.clone()
        };
        with_image_cache_disabled(|| {
            decode_image_cached(&other, None, 0, OFF).expect("decodes but not cached");
        });
        assert_eq!(image_cache_bytes(), before, "bypass insert grew the cache");

        // The next normal decode inserts again.
        let third = ImageData { lab: false,
                mask_image: None,
            data: Arc::new(vec![0, 0, 255, 255, 0, 0]),
            ..image.clone()
        };
        decode_image_cached(&third, None, 0, OFF).expect("decodes and caches");
        assert!(image_cache_bytes() > before, "normal decode did not insert");
    }

    #[test]
    fn decoded_images_are_cached_between_draws() {
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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

        let inverted = ImageData { lab: false,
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
            data: Arc::new(vec![38, 160, 62, 3, 128, 209, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 248, 0, 128, 8]),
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
            rgba
                .chunks_exact(4)
                .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2]),
            "a gray image must not develop a hue"
        );
    }

    /// Group 3 (`/K` >= 0) has no decoder here: an image must draw nothing
    /// rather than paint a bitmap decoded from its still-compressed bytes.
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
            data: Arc::new(vec![38, 174, 221, 132, 8, 42, 77, 82]),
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
            data: Arc::new(vec![38, 174, 221, 132, 8, 42, 77, 82, 76, 116, 8, 37, 73, 192, 4, 0, 64]),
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
                "####....",
                ".####...",
                "..#..#..",
                ".#....#.",
                "#....###",
                ".....###",
                "....#.#.",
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
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let mask = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let make = |color_space: ImageColorSpace, data: Vec<u8>, smask: Option<Arc<ImageData>>| {
            ImageData { lab: false,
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
            }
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
        let image = |color_space: ImageColorSpace, data: Vec<u8>| ImageData { lab: false,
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
        let grayscale = |value: u8| ImageData { lab: false,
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
        let red = |smask: Option<Arc<ImageData>>| ImageData { lab: false,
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
    /// still produces correct colours — matching pdfium's rendering where
    /// the gradient axis direction accounts for the flip.
    /// 2048-stop gradient with Y-flip: same as above but with many stops,
    /// exercising the general Gradient stage (not EvenlySpaced2StopGradient).
    #[test]
    fn many_stop_gradient_with_y_flip_produces_correct_colours() {
        let n = 2048;
        let stops: Vec<(f32, [f32; 4])> = (0..n)
            .map(|i| {
                let t = i as f32 / (n - 1) as f32;
                // Simple red→blue interpolation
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
        // Gradient from (50, 50) to (450, 465) in µpt (PDF user space, Y-up)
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
        // Viewport transform includes the Y-flip: maps µpt to device pixels (Y-down)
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
        // At the start of the gradient (x≈50), red dominates
        assert!(r_start > b_start, "start should be red-dominant");
        // At the end of the gradient (x≈450), blue dominates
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
        assert!(r_bottom > b_bottom, "bottom should be red, got {r_bottom}/{b_bottom}");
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
            .map(|col| {
                tile_origin(
                    Transform::identity(),
                    0.0,
                    0.0,
                    col,
                    0,
                    7.68,
                    7.68,
                )
                .0
            })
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
        let image = crate::ImageData { lab: false,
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
        assert_eq!(exempt.pixel(5, 10).unwrap().red(), 255, "the image must survive the mask");
        assert_eq!(exempt.pixel(5, 10).unwrap().green(), 0);
        assert_eq!(exempt.pixel(15, 10).unwrap(), tiny_skia::PremultipliedColorU8::from_rgba(255, 255, 255, 255).unwrap(), "the path must be masked away");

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
            let p = |x: f32, y: f32| Point { x: (x * 1_000_000.0) as i64, y: (y * 1_000_000.0) as i64 };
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
        assert_eq!(snapped(0.375, 0.375, 503.25, 359.25), (0.0, 0.0, 503.0, 359.0));
        // 9.154 -> 9: the left edge moves up to the next whole pixel.
        assert_eq!(snapped(9.154, 9.0, 495.154, 351.0), (9.0, 9.0, 495.0, 351.0));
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
        assert!(gray[..3].iter().all(|channel| (17..=19).contains(channel)), "{gray:?}");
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
        let mask = |value: u8| ImageData { lab: false,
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
        let image = |colour: u8, matte: Option<Arc<Vec<f32>>>| ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        let full = super::with_image_decode_cap(None, || decode_image(&image, 0, OFF))
            .expect("full decode");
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
    fn decode_budget_rejects_huge_declared_images_before_allocation() {
        use super::{decode_image, ImageData};
        // Declared 20000x20000 (1.6 GB RGBA) with a tiny data buffer: the
        // budget check must reject on dimensions alone, before the decoder
        // touches the (nonsense) data.
        let image = ImageData { lab: false,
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
        let image = ImageData { lab: false,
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
        assert!((60..=61).contains(&min_x), "{min_x}..{max_x} x {min_y}..{max_y}");
        assert!((38..=41).contains(&(max_x - min_x)), "{min_x}..{max_x} x {min_y}..{max_y}");
        assert!((60..=61).contains(&min_y), "{min_x}..{max_x} x {min_y}..{max_y}");
        assert!((38..=41).contains(&(max_y - min_y)), "{min_x}..{max_x} x {min_y}..{max_y}");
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
            tinted
                .as_mut()
                .fill_path_exact_aa(&path, &paint, FillRule::Winding, Transform::identity(), None);
            let mut outer_builder = PathBuilder::new();
            outer_builder.move_to(4.0, 6.0);
            outer_builder.line_to(55.0, 4.0);
            outer_builder.quad_to(60.0, 34.0, 48.0, 59.0);
            outer_builder.line_to(10.0, 56.0);
            outer_builder.close();
            let outer_path = outer_builder.finish().unwrap();
            let mut outer_mask = Mask::new(64, 64).unwrap();
            outer_mask.fill_path_exact_aa(
                &outer_path,
                FillRule::Winding,
                true,
                Transform::identity(),
            );
            for (background, outer) in backgrounds
                .iter()
                .flat_map(|background| [(*background, None), (*background, Some(&outer_mask))])
            {
                let mut old = Pixmap::new(64, 64).unwrap();
                old.fill(tiny_skia::Color::from_rgba(
                    background[0],
                    background[1],
                    background[2],
                    background[3],
                )
                .unwrap());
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
}

#[cfg(test)]
mod matte_tests {
    use super::unmatt;

    #[test]
    fn matte_unpremultiplies_before_the_ink_pass() {
        let alpha = 128.0 / 255.0;
        let components = [0.0, alpha, 0.0, 0.0];
        let out = unmatt(components, alpha, &[0.0; 4]);
        assert!((out[1] - 1.0).abs() < 1e-4, "{out:?}");
        assert!(unmatt(components, 0.0, &[0.0; 4]).iter().all(|v| *v == 0.0));
    }
}

#[cfg(test)]
mod jpx_cmyk_tests {
    use super::{decode_image_cmyk_ink, InkPass};
    use crate::{Bpc, ImageColorSpace, ImageData, ImageFilter};
    use std::sync::Arc;

    #[test]
    fn a_cmyk_jpx_image_is_complemented_per_pass() {
        let image = ImageData {
            lab: false,
            width: 1,
            height: 1,
            bits_per_component: 8,
            color_space: ImageColorSpace::Cmyk,
            filter: ImageFilter::Jpx,
            data: Arc::new(
                include_bytes!("../tests/fixtures/cmyk_magenta.jp2")
                    .to_vec(),
            ),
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
        let cmy = decode_image_cmyk_ink(&image, InkPass::Cmy, None, 0, Bpc::Off).expect("cmy pass");
        assert_eq!(&cmy.data()[..4], &[255, 0, 255, 255]);
        let k = decode_image_cmyk_ink(&image, InkPass::K, None, 0, Bpc::Off).expect("k pass");
        assert_eq!(&k.data()[..4], &[255, 255, 255, 255]);
    }
}