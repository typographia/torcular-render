//! Render entry points, tiling, band scheduling, cancellation and PNG output.

use super::*;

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

pub(crate) struct InkDestScope(Option<Arc<IccProfile>>);

impl Drop for InkDestScope {
    fn drop(&mut self) {
        let saved = self.0.take();
        INK_DEST.with(|slot| *slot.borrow_mut() = saved);
    }
}

pub(crate) fn enter_ink_group(icc: Option<&Arc<IccProfile>>) -> InkDestScope {
    let saved = INK_DEST.with(|slot| slot.replace(icc.cloned()));
    InkDestScope(saved)
}

pub(crate) fn current_ink_dest() -> Option<Arc<IccProfile>> {
    INK_DEST.with(|slot| slot.borrow().clone())
}

thread_local! {
    /// The active render's cancel handle.  A TLS slot threads the flag
    /// through every recursive `draw_ops` entry point (transparency
    /// groups, soft masks, patterns) without changing their signatures.
    static ACTIVE_CANCEL: RefCell<Option<CancelHandle>> = const { RefCell::new(None) };
    /// Sibling cancellation installed on `render_parallel` workers so one
    /// cancelled or failed band stops the others promptly.
    static EXTRA_CANCEL: RefCell<Option<CancelHandle>> = const { RefCell::new(None) };
    /// Wall-clock deadline for the active render.  Unlike the flag this
    /// works on a single thread: a browser worker can bound a pathological
    /// page without any cross-thread signalling.
    static RENDER_DEADLINE: Cell<Option<web_time::Instant>> = const { Cell::new(None) };
    /// Optional host cancellation probe, polled with the other flags.  A wasm
    /// embedder uses it to observe a shared atomic flag written by another
    /// thread; native callers can close over an `Arc<AtomicBool>`.
    static CANCEL_PROBE: RefCell<Option<Box<dyn Fn() -> bool>>> = const { RefCell::new(None) };
}

/// Runs `f` with a wall-clock deadline: past it, every render in scope
/// aborts with [`RenderError::cancelled`].
pub fn with_render_deadline<T>(deadline: Option<web_time::Instant>, f: impl FnOnce() -> T) -> T {
    RENDER_DEADLINE.with(|slot| {
        let previous = slot.replace(deadline);
        let result = f();
        slot.set(previous);
        result
    })
}

/// Installs `handle` for the duration of `f`; nested renders keep the
/// innermost handle.  Returns the render's result unchanged on success.
pub fn with_cancel_handle<T>(handle: CancelHandle, f: impl FnOnce() -> T) -> T {
    ACTIVE_CANCEL.with(|slot| {
        let previous = slot.borrow_mut().replace(handle);
        let result = f();
        *slot.borrow_mut() = previous;
        result
    })
}

/// Installs `probe` as an additional cancellation source for the duration of
/// `f`; it is called from every cancellation check alongside the flags and
/// deadline.  Nested scopes restore the previous probe.
pub fn with_cancel_probe<T>(probe: impl Fn() -> bool + 'static, f: impl FnOnce() -> T) -> T {
    CANCEL_PROBE.with(|slot| {
        let previous = slot.borrow_mut().replace(Box::new(probe));
        let result = f();
        *slot.borrow_mut() = previous;
        result
    })
}

pub(crate) fn with_extra_cancel_handle<T>(handle: CancelHandle, f: impl FnOnce() -> T) -> T {
    EXTRA_CANCEL.with(|slot| {
        let previous = slot.borrow_mut().replace(handle);
        let result = f();
        *slot.borrow_mut() = previous;
        result
    })
}

pub(crate) fn current_cancel_handle() -> Option<CancelHandle> {
    ACTIVE_CANCEL.with(|slot| slot.borrow().clone())
}

pub(crate) fn current_render_deadline() -> Option<web_time::Instant> {
    RENDER_DEADLINE.with(Cell::get)
}

pub(crate) fn render_cancelled() -> bool {
    if ACTIVE_CANCEL.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(CancelHandle::is_cancelled)
    }) {
        return true;
    }
    if EXTRA_CANCEL.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(CancelHandle::is_cancelled)
    }) {
        return true;
    }
    if RENDER_DEADLINE
        .with(Cell::get)
        .is_some_and(|deadline| web_time::Instant::now() >= deadline)
    {
        return true;
    }
    CANCEL_PROBE.with(|slot| slot.borrow().as_ref().is_some_and(|probe| probe()))
}

pub fn render(list: &DisplayList, viewport: &Viewport) -> Result<Pixmap, RenderError> {
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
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
pub(crate) enum TypeKind {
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
pub(crate) fn paint_type_map(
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

pub(crate) fn paint_type_bbox(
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
pub(crate) fn device_extents(bbox: Rect, transform: Transform) -> Option<(f32, f32, f32, f32)> {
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
        let mut point = tiny_skia::Point::from_xy(x as f32 / 1_000_000.0, y as f32 / 1_000_000.0);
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
pub(crate) fn flatten_over_white(mut pixmap: Pixmap) -> Result<Pixmap, RenderError> {
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    // Equivalent to drawing the premultiplied pixmap over an opaque white
    // bitmap with SourceOver, matching tiny-skia's high-precision stages
    // (`load_8888` normalization, `mad(dst, 1 - src_a, src)`, round ties-even)
    // but in place and without a second full-page allocation or pattern
    // pipeline pass.
    const FACTOR: f32 = 1.0 / 255.0;
    const PIXELS_PER_CHECK: usize = 4096;
    let white = 255.0f32 * FACTOR;
    let round_u8 = |value: f32| -> u8 { (value.max(0.0).min(1.0) * 255.0).round_ties_even() as u8 };
    let data = pixmap.data_mut();
    for (chunk_index, chunk) in data
        .as_chunks_mut::<4>()
        .0
        .chunks_mut(PIXELS_PER_CHECK)
        .enumerate()
    {
        if chunk_index != 0 && render_cancelled() {
            return Err(RenderError::cancelled());
        }
        for pixel in chunk {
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
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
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
    // Compact the padded raster in place instead of allocating a second tile
    // buffer, copying into it and re-zeroing it.  Every destination row starts
    // before its source row, so the forward copy cannot overwrite unread data.
    let cols = width.max(1) as usize;
    let rows = height.max(1) as usize;
    let dst_stride = cols * 4;
    let src_stride = padded_width as usize * 4;
    let mut rgba = padded.take();
    for row in 0..rows {
        if row & 15 == 0 && render_cancelled() {
            return Err(RenderError::cancelled());
        }
        let src = (row + BLEED as usize) * src_stride + BLEED as usize * 4;
        rgba.copy_within(src..src + dst_stride, row * dst_stride);
    }
    rgba.truncate(rows * dst_stride);
    let size = IntSize::from_wh(cols as u32, rows as u32).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} tile"),
    })?;
    let tile = Pixmap::from_vec(rgba, size).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} tile"),
    })?;
    flatten_over_white(tile)
}

/// Renders one horizontal band of `list` into `output`, using the page's
/// original transform so the band's rows are byte-identical to [`render`].
///
/// [`render_tile`] translates the transform by the tile origin, which rounds
/// sub-pixel coordinates at a different f32 magnitude and can shift analytic
/// antialiasing by one coverage step at a tile edge.  That is fine for a
/// viewer's independently composited tiles, but a progressive job must stitch
/// its bands into one bitmap that equals the synchronous render, so here the
/// page transform is left untouched: the band is painted into a cleared
/// full-page scratch pixmap with a device-space cull rectangle and the rows
/// are copied out.  Ops whose device bounds cannot reach the band are skipped
/// with the same margin the tiled renderer uses; every op that can touch the
/// band is drawn in display-list order, so each row is exactly what the
/// one-shot render produces.
pub(crate) fn render_band_into(
    scratch: &mut Pixmap,
    output: &mut Pixmap,
    list: &DisplayList,
    viewport: &Viewport,
    y: u32,
    rows: u32,
) -> Result<(), RenderError> {
    let width = viewport.pixel_width();
    if width == 0 || rows == 0 || y >= output.height() {
        return Ok(());
    }
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    scratch.fill(Color::TRANSPARENT);
    let transform = skia_transform(viewport.transform());
    let clip = DeviceClip {
        x: 0.0,
        y: y as f32,
        width: width as f32,
        height: rows as f32,
    };
    draw_ops_culled(
        &mut scratch.as_mut(),
        &list.ops,
        transform,
        viewport,
        None,
        Some(clip),
        true,
    )?;
    let row_bytes = width as usize * 4;
    let rows = rows.min(output.height() - y);
    for row in 0..rows as usize {
        if row & 31 == 0 && render_cancelled() {
            return Err(RenderError::cancelled());
        }
        let offset = (y as usize + row) * row_bytes;
        output.data_mut()[offset..offset + row_bytes]
            .copy_from_slice(&scratch.data()[offset..offset + row_bytes]);
    }
    Ok(())
}

/// A page split into horizontal bands.  This is the one scheduling shape the
/// parallel renderer and the progressive [`crate::RenderJob`] share: both
/// derive every band's `(y, rows)` range from it, so they cannot disagree on
/// where a band starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandSchedule {
    height: u32,
    band_height: u32,
    count: u32,
}

impl BandSchedule {
    /// Splits `height` rows into at most `bands` near-equal bands.  A zero
    /// height produces an empty schedule.
    pub fn from_count(height: u32, bands: u32) -> Self {
        if height == 0 {
            return Self {
                height,
                band_height: 0,
                count: 0,
            };
        }
        let bands = bands.max(1).min(height);
        let band_height = height.div_ceil(bands);
        let count = height.div_ceil(band_height);
        Self {
            height,
            band_height,
            count,
        }
    }

    /// Splits `height` rows into bands of at most `band_height` rows.
    pub fn from_band_height(height: u32, band_height: u32) -> Self {
        let band_height = band_height.max(1);
        let count = if height == 0 {
            0
        } else {
            height.div_ceil(band_height)
        };
        Self {
            height,
            band_height,
            count,
        }
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn band_height(&self) -> u32 {
        self.band_height
    }

    /// The `(y, rows)` range of band `index`, or `None` past the last band.
    pub fn band(&self, index: u32) -> Option<(u32, u32)> {
        if index >= self.count {
            return None;
        }
        let y = index * self.band_height;
        let rows = self.band_height.min(self.height - y);
        if rows == 0 {
            None
        } else {
            Some((y, rows))
        }
    }
}

/// Rasterises one page in horizontal bands on native threads.  Each band is
/// produced by render_tile, so the display list and per-op work are unchanged;
/// only scheduling is parallel.  threads is clamped to the page height and to
/// one, which keeps the serial renderer as the fallback.  The active render
/// deadline and cancel handle are propagated to every worker, and one worker
/// failing or observing cancellation stops the others through a shared band
/// handle.
#[cfg(not(target_arch = "wasm32"))]
pub fn render_parallel(
    list: &DisplayList,
    viewport: &Viewport,
    threads: usize,
) -> Result<Pixmap, RenderError> {
    if render_cancelled() {
        return Err(RenderError::cancelled());
    }
    let width = viewport.pixel_width();
    let height = viewport.pixel_height();
    let threads = threads.max(1).min(height.max(1) as usize);
    if threads <= 1 || width == 0 || height == 0 {
        return render(list, viewport);
    }
    let mut output = Pixmap::new(width, height).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} pixmap"),
    })?;
    let schedule = BandSchedule::from_count(height, threads as u32);
    // Image caches are thread-local; split the budget so N bands cannot
    // multiply the configured image memory by N.
    let image_budget = image_cache_budget().max(1) / threads;
    let parent_cancel = current_cancel_handle();
    let parent_deadline = current_render_deadline();
    let band_cancel = CancelHandle::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for index in 0..schedule.count() {
            let Some((y, rows)) = schedule.band(index) else {
                break;
            };
            let parent = parent_cancel.clone();
            let deadline = parent_deadline;
            let worker_cancel = band_cancel.clone();
            let signal = band_cancel.clone();
            handles.push((
                y,
                scope.spawn(move || {
                    let result = with_render_deadline(deadline, || {
                        with_extra_cancel_handle(worker_cancel, || {
                            set_image_cache_budget(image_budget);
                            match parent {
                                Some(handle) => with_cancel_handle(handle, || {
                                    render_tile(list, viewport, 0, y, width, rows)
                                }),
                                None => render_tile(list, viewport, 0, y, width, rows),
                            }
                        })
                    });
                    if result.is_err() {
                        signal.cancel();
                    }
                    result
                }),
            ));
        }
        let mut failure: Option<RenderError> = None;
        for (y, handle) in handles {
            match handle.join() {
                Ok(Ok(tile)) => {
                    if failure.is_some() {
                        continue;
                    }
                    let row_bytes = width.max(1) as usize * 4;
                    let rows = tile.height().min(height - y) as usize;
                    for row in 0..rows {
                        if row & 63 == 0 && render_cancelled() {
                            band_cancel.cancel();
                            if failure.is_none() {
                                failure = Some(RenderError::cancelled());
                            }
                            break;
                        }
                        let src = row * row_bytes;
                        let dst = (y as usize + row) * row_bytes;
                        output.data_mut()[dst..dst + row_bytes]
                            .copy_from_slice(&tile.data()[src..src + row_bytes]);
                    }
                }
                Ok(Err(error)) => {
                    band_cancel.cancel();
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
                Err(_) => {
                    band_cancel.cancel();
                    if failure.is_none() {
                        failure = Some(RenderError {
                            message: "parallel render worker panicked".to_string(),
                        });
                    }
                }
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    })?;
    Ok(output)
}

/// Encodes straight RGBA8 pixels as a PNG with the workspace's canonical
/// encoder settings.  The same encoder backs [`write_png`], so callers that
/// hold raw pixels (image extraction) reuse it instead of linking a second
/// PNG writer.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, RenderError> {
    let expected = u64::from(width) * u64::from(height) * 4;
    if rgba.len() as u64 != expected {
        return Err(RenderError {
            message: format!(
                "png: {width}x{height} needs {expected} bytes, got {}",
                rgba.len()
            ),
        });
    }
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|error| RenderError {
            message: format!("png: {error}"),
        })?;
        writer.write_image_data(rgba).map_err(|error| RenderError {
            message: format!("png: {error}"),
        })?;
    }
    Ok(bytes)
}

pub fn write_png(pixmap: &Pixmap, path: &Path) -> Result<(), RenderError> {
    write_png_with_speed(pixmap, path, false)
}

/// Writes a PNG with the canonical encoder settings by default.  `fast`
/// selects the zlib "fast" level: pixels are identical but the compressed
/// bytes (and file size) differ, so callers opt in explicitly.
pub fn write_png_with_speed(pixmap: &Pixmap, path: &Path, fast: bool) -> Result<(), RenderError> {
    let file = std::fs::File::create(path).map_err(|error| RenderError {
        message: format!("{}: {error}", path.display()),
    })?;
    let writer = std::io::BufWriter::new(file);
    write_png_with_speed_to(pixmap, writer, fast).map_err(|error| RenderError {
        message: format!("{}: {}", path.display(), error.message),
    })
}

/// PNG encoding into any sink, so hosts can return bytes instead of a file.
pub fn write_png_with_speed_to<W: std::io::Write>(
    pixmap: &Pixmap,
    writer: W,
    fast: bool,
) -> Result<(), RenderError> {
    let mut encoder = png::Encoder::new(writer, pixmap.width(), pixmap.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    if fast {
        encoder.set_compression(png::Compression::Fast);
    }
    let mut writer = encoder.write_header().map_err(|error| RenderError {
        message: format!("png header: {error}"),
    })?;
    writer
        .write_image_data(pixmap.data())
        .map_err(|error| RenderError {
            message: format!("png data: {error}"),
        })?;
    Ok(())
}
