//! L3 — the display list and the render backend boundary.
//!
//! The display list is device-neutral: absolute page coordinates, no DPI, no
//! y-down flip.  A backend receives it after the viewport transform has been
//! applied by the caller.

use std::sync::Arc;

use torcular_layout::{Point, Rect};

pub mod cmyk;
pub mod cpu;
pub mod icc;

pub use cpu::{
    clear_image_cache, image_cache_budget, image_cache_bytes, prune_image_cache, render,
    render_tile, set_image_cache_budget, with_cancel_handle, with_image_cache_disabled,
    with_image_decode_cap, with_render_deadline, write_png, write_png_with_speed, CancelHandle,
    RenderError,
    Viewport,
};

/// The colour space of an image XObject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageColorSpace {
    Gray,
    Rgb,
    Cmyk,
    Indexed,
}

/// How `ImageData::data` must be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageFilter {
    Raw,
    Dct,
    Jbig2 {
        /// Decoded `/JBIG2Globals` stream, if the image references one.
        globals: Option<Arc<Vec<u8>>>,
    },
    Jpx,
}

/// An image XObject ready for the renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub bits_per_component: u8,
    pub color_space: ImageColorSpace,
    pub filter: ImageFilter,
    pub data: Arc<Vec<u8>>,
    /// RGB palette for an `/Indexed` image, one entry per sample value.
    pub palette: Option<Arc<Vec<[u8; 3]>>>,
    /// `/Mask` colour-key ranges, alternating minimum and maximum.
    pub mask_ranges: Option<Arc<Vec<i64>>>,
    /// `/Decode` array mapping raw samples to component values.  Defaults
    /// are 0..1 for colour components and 0..(2^bpc-1) for an index.
    pub decode: Option<Arc<Vec<f32>>>,
    /// `/ImageMask true`: one-bit stencil painted with the current fill
    /// colour.  Sample 0 paints and sample 1 is transparent by default.
    pub image_mask: bool,
    /// Optional `/SMask` grayscale image used as per-pixel alpha.
    pub smask: Option<Arc<ImageData>>,
    /// `/Mask` stencil stream (an ImageMask or grayscale XObject that clips
    /// this image's pixels; ISO 32000-1 8.9.6.4).  pdfium renders it like an
    /// /SMask via DrawMaskedImage — the stencil stretches to the device rect
    /// independently — with the stencil polarity (a 0 sample paints).
    pub mask_image: Option<Arc<ImageData>>,
    /// `/Matte` from the `/SMask` dictionary, in the colour space of this
    /// image.  When present the decoded colour samples are preblended with
    /// the mask alpha and must be unmatted before compositing.
    pub matte: Option<Arc<Vec<f32>>>,
    /// Matrix/TRC `/ICCBased` profile applied after decoding.
    pub icc: Option<Arc<icc::IccTransform>>,
    /// `/Interpolate true`: sample bilinearly when magnifying.  Without it
    /// magnification samples the nearest source pixel; minification is
    /// area-averaged either way (pdfium `CStretchEngine::WeightTable`).
    pub interpolate: bool,
}

/// The blend modes Torcular currently understands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    pub fn from_pdf_name(name: &[u8]) -> Self {
        match name {
            b"Multiply" => Self::Multiply,
            b"Screen" => Self::Screen,
            b"Overlay" => Self::Overlay,
            b"Darken" => Self::Darken,
            b"Lighten" => Self::Lighten,
            b"ColorDodge" => Self::ColorDodge,
            b"ColorBurn" => Self::ColorBurn,
            b"HardLight" => Self::HardLight,
            b"SoftLight" => Self::SoftLight,
            b"Difference" => Self::Difference,
            b"Exclusion" => Self::Exclusion,
            b"Hue" => Self::Hue,
            b"Saturation" => Self::Saturation,
            b"Color" => Self::Color,
            b"Luminosity" => Self::Luminosity,
            _ => Self::Normal,
        }
    }
}

/// A shading's geometry.  Only axial shadings are lowered for now.
#[derive(Clone, Debug, PartialEq)]
pub enum ShadingKind {
    Axial {
        start: [f32; 2],
        end: [f32; 2],
    },
    Radial {
        start: [f32; 2],
        start_radius: f32,
        end: [f32; 2],
        end_radius: f32,
    },
    Sampled {
        bounds: Rect,
        clip: Option<Rect>,
        background: Option<[f32; 4]>,
        width: u32,
        height: u32,
        pixels: Arc<Vec<u8>>,
    },
}

/// A shading with sampled colour stops.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadingData {
    pub kind: ShadingKind,
    /// The shading coordinates (`kind`) live in PATTERN space for a
    /// `/PatternType 2`; this matrix maps pattern space to user space
    /// (points) — pdfium composes it into mtObject2Bitmap and inverts the
    /// product for the per-pixel evaluation.
    pub matrix: [f32; 6],
    pub stops: Vec<(f32, [f32; 4])>,
    pub extend: [bool; 2],
    /// `/Background` colour painted outside a non-extended axial/radial cone.
    pub background: Option<[f32; 4]>,
    /// `/BBox` of an axial/radial shading, in shading space.
    pub bbox: Option<Rect>,
}

/// A tiling pattern (PDF PatternType 1) lowered for the backend.  The cell
/// content is a display list in page space for tile (0, 0); the backend
/// rasterises it once and replicates it by the `/XStep`/`/YStep` grid instead
/// of re-running the cell per tile (pdfium `CPDF_RenderTiling::Draw`,
/// cpdf_rendertiling.cpp:82-276).
#[derive(Clone, Debug, PartialEq)]
pub struct TilingPatternData {
    /// Cell marks in page space for the tile at pattern origin.
    pub cell: Arc<DisplayList>,
    /// Pattern space -> page space (`/Matrix` composed with the CTM at the
    /// beginning of the content stream).
    pub matrix: [f32; 6],
    /// `/BBox` in pattern space.
    pub bbox: [f32; 4],
    pub x_step: f32,
    pub y_step: f32,
    /// `/PaintType 1`: the cell paints its own colours.  An uncoloured cell
    /// is an alpha mask painted with `DrawOp::TilingPattern::tint`.
    pub colored: bool,
}

/// One segment of a path in PDF user space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathSegment {
    MoveTo(Point),
    LineTo(Point),
    CubicTo {
        control1: Point,
        control2: Point,
        to: Point,
    },
    Close,
}

/// Stroke line cap (PDF `J`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StrokeCap {
    #[default]
    Butt,
    Round,
    Square,
}

/// Stroke line join (PDF `j`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StrokeJoin {
    #[default]
    Miter,
    Round,
    Bevel,
}

/// Per-glyph data for pdfium's bitmap-glyph origin snapping.  `origin` and
/// `advance` are page-space, unsnapped; the backend rounds the device origin
/// and shifts a glyph by one device pixel when the accumulated fractional
/// advance error exceeds half a pixel (pdfium `AdjustGlyphSpace`,
/// cfx_renderdevice.cpp:52-92).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphSnap {
    pub origin: Point,
    /// Page-space displacement to the next glyph of the run.
    pub advance: Point,
    /// Text object id: glyphs of one run share it.
    pub run: u32,
    /// Effective font size in page points; text above 50 device pixels is
    /// drawn as an outline without origin snapping.
    pub size: f32,
}

/// The non-width part of the stroking parameters (PDF `J`, `j`, `M`, `d`).
/// `None` on a path means the defaults: butt cap, miter join, limit 10, solid.
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeStyle {
    pub cap: StrokeCap,
    pub join: StrokeJoin,
    pub miter_limit: f32,
    /// Dash lengths in user space; empty means a solid line.
    pub dash: Vec<f32>,
    pub dash_offset: f32,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            cap: StrokeCap::Butt,
            join: StrokeJoin::Miter,
            miter_limit: 10.0,
            dash: Vec::new(),
            dash_offset: 0.0,
        }
    }
}

/// One resolved draw operation.  Order is meaning and must not be changed by
/// a backend.
#[derive(Clone, Debug, PartialEq)]
pub enum DrawOp {
    /// A filled or stroked path, already flattened to page coordinates.
    Path {
        segments: Vec<PathSegment>,
        bbox: Rect,
        fill: Option<[f32; 4]>,
        stroke: Option<[f32; 4]>,
        width: f32,
        /// Cap/join/miter/dash; `None` means the PDF defaults.
        stroke_style: Option<Arc<StrokeStyle>>,
        even_odd: bool,
        /// Bitmap-glyph snapping data (fill-only text below 50 device px).
        glyph: Option<GlyphSnap>,
        /// The graphics-state blend mode.  Per ISO 32000 the marking
        /// operation blends against the current backdrop directly — the
        /// enclosing group buffer — not against a fresh isolated group.
        blend: BlendMode,
    },
    /// A run of glyphs with resolved positions and a font reference.
    GlyphRun {
        font: String,
        size: f64,
        origin: Point,
        text: String,
        bbox: Rect,
        blend: BlendMode,
    },
    /// An image placed in a box.
    Image {
        bbox: Rect,
        image: Arc<ImageData>,
        /// Image unit square -> page space (the CTM at `Do` time).
        matrix: [f32; 6],
        /// Stencil tint (the current fill colour) for an /ImageMask image.
        tint: Option<[f32; 4]>,
        alpha: f32,
        blend: BlendMode,
    },
    /// A tiling pattern: the cell is rasterised once and replicated over the
    /// tile grid inside `bbox` (usually the filled path's clip).
    TilingPattern {
        /// Page-space bounds the tiles have to cover.
        bbox: Rect,
        pattern: Arc<TilingPatternData>,
        /// Paint colour for an uncoloured pattern; ignored when coloured.
        tint: Option<[f32; 4]>,
        /// Constant alpha and blend for the composited tiled result.
        alpha: f32,
        blend: BlendMode,
    },
    /// An axial/radial shading painted into `bbox`.
    Shading {
        bbox: Rect,
        shading: Arc<ShadingData>,
        alpha: f32,
        /// The sampled texture must be mirrored vertically because the CTM
        /// reverses the page y axis.
        flip_y: bool,
        blend: BlendMode,
        /// True when the shading was selected as a `/PatternType 2` colour
        /// (`scn`); false for a direct `sh`.  pdfium composes the two paths
        /// differently and the oracle build's shading output differs
        /// accordingly (the pattern path needs the page device transform
        /// applied twice in the per-pixel inverse; see the renderer).
        via_pattern: bool,
    },
    /// A transparency group with a constant alpha and blend mode.
    Group {
        /// Constant alpha applied once to the composited group buffer.
        alpha: f32,
        blend: BlendMode,
        /// `/Group /I`: the group starts from an empty (transparent)
        /// backdrop instead of the page content.
        isolated: bool,
        /// `/Group /K`: each child composites against the group's initial
        /// backdrop rather than the running group result.
        knockout: bool,
        ops: Vec<DrawOp>,
    },
    /// A soft-masked group.  `mask` is a display list rendered to a mask.
    SoftMask {
        mask: Arc<DisplayList>,
        luminance: bool,
        /// Optional transfer function LUT applied to the mask values.
        transfer: Option<Arc<[u8; 256]>>,
        /// `/SMask /BC` (already converted to RGB) for a luminosity mask.
        /// `None` keeps pdfium's default opaque-black backdrop.
        backdrop: Option<[f32; 4]>,
        ops: Vec<DrawOp>,
    },
    /// A stencil (`/ImageMask`) used as the mask for a fill pattern: `ops`
    /// are the pattern's marks, painted through the stencil alpha.
    StencilMask {
        mask: Arc<ImageData>,
        /// Image unit square -> page space (the CTM at `Do` time).
        matrix: [f32; 6],
        bbox: Rect,
        alpha: f32,
        blend: BlendMode,
        ops: Vec<DrawOp>,
    },
    /// A clip group; ops inside are clipped to `bbox` (or the exact path in
    /// `segments` when present).
    Clip {
        bbox: Rect,
        segments: Vec<PathSegment>,
        /// `W*` clips with the even-odd rule; `W` uses nonzero winding.
        even_odd: bool,
        /// Clip to the *stroke band* of `segments` instead of its fill.  This
        /// is pdfium's `SetClip_PathStroke`; a pattern used as the stroke
        /// colour is painted through this band (cpdf_renderstatus.cpp
        /// `ClipPattern..SelectClipPath`).
        stroke: Option<Arc<ClipStroke>>,
        ops: Vec<DrawOp>,
    },
}

/// The stroking parameters of a stroked clip.  The band is the outline that a
/// `DrawOp::Path` with the same width/style would cover.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipStroke {
    pub width: f32,
    /// Cap/join/miter/dash; `None` means the PDF defaults.
    pub style: Option<Arc<StrokeStyle>>,
}

impl DrawOp {
    pub fn bbox(&self) -> Rect {
        match self {
            Self::Path { bbox, .. }
            | Self::Image { bbox, .. }
            | Self::Shading { bbox, .. }
            | Self::TilingPattern { bbox, .. }
            | Self::StencilMask { bbox, .. }
            | Self::Clip { bbox, .. } => *bbox,
            Self::GlyphRun { bbox, .. } => *bbox,
            Self::Group { .. } | Self::SoftMask { .. } => Rect::ZERO,
        }
    }
}

/// A page's ordered drawing operations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DisplayList {
    pub ops: Vec<DrawOp>,
}

impl DisplayList {
    pub fn push(&mut self, op: DrawOp) {
        self.ops.push(op);
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Removes every text marking from the list, in place.
    ///
    /// Text is identified as [`DrawOp::GlyphRun`] markers and `DrawOp::Path`
    /// ops carrying glyph-snap data (the lowered fill-only glyph outlines);
    /// both are dropped.  Text painted as plain path outlines (stroke text,
    /// Type3 and pattern text without snap data) is not distinguishable from
    /// artwork here and is kept — the same visibility the display list has
    /// everywhere else.  Groups, soft masks, clips and tiling-pattern cells
    /// are recursed into; shared `Arc` payloads are cloned only when they
    /// actually contain text to remove.
    pub fn strip_text(&mut self) {
        Self::strip_text_ops(&mut self.ops);
    }

    fn strip_text_ops(ops: &mut Vec<DrawOp>) {
        ops.retain(|op| match op {
            DrawOp::GlyphRun { .. } => false,
            DrawOp::Path { glyph, .. } => glyph.is_none(),
            _ => true,
        });
        for op in ops.iter_mut() {
            match op {
                DrawOp::Group { ops: nested, .. } | DrawOp::StencilMask { ops: nested, .. }
                | DrawOp::Clip { ops: nested, .. } => Self::strip_text_ops(nested),
                DrawOp::SoftMask { mask, ops: nested, .. } => {
                    // A soft mask can be built from text shapes; only take
                    // the shared-list clone cost when it has text.
                    if DisplayList::ops_have_text(&mask.ops) {
                        Arc::make_mut(mask).strip_text();
                    }
                    Self::strip_text_ops(nested);
                }
                DrawOp::TilingPattern { pattern, .. } => {
                    // Only take the shared-cell clone cost when the cell
                    // really has text in it.
                    if DisplayList::ops_have_text(&pattern.cell.ops) {
                        let data = Arc::make_mut(pattern);
                        Arc::make_mut(&mut data.cell).strip_text();
                    }
                }
                _ => {}
            }
        }
    }

    fn ops_have_text(ops: &[DrawOp]) -> bool {
        ops.iter().any(|op| match op {
            DrawOp::GlyphRun { .. } => true,
            DrawOp::Path { glyph, .. } => glyph.is_some(),
            DrawOp::Group { ops, .. } | DrawOp::StencilMask { ops, .. }
            | DrawOp::Clip { ops, .. } => Self::ops_have_text(ops),
            DrawOp::SoftMask { mask, ops, .. } => {
                Self::ops_have_text(&mask.ops) || Self::ops_have_text(ops)
            }
            DrawOp::TilingPattern { pattern, .. } => Self::ops_have_text(&pattern.cell.ops),
            _ => false,
        })
    }

    /// Approximate heap bytes retained by this list: the op array plus image
    /// samples, palettes, nested pattern/group/mask lists and segment arrays.
    /// Shared images are counted once.  A viewer uses it as a cache budget,
    /// so overestimating slightly is safer than undercounting.
    pub fn estimated_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        std::mem::size_of::<Self>() + self.estimated_op_bytes(&mut seen)
    }

    fn estimated_op_bytes(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        Self::ops_estimated_bytes(&self.ops, self.ops.capacity(), seen)
    }

    fn ops_estimated_bytes(
        ops: &[DrawOp],
        capacity: usize,
        seen: &mut std::collections::HashSet<usize>,
    ) -> usize {
        let mut bytes = capacity * std::mem::size_of::<DrawOp>();
        for op in ops {
            match op {
                DrawOp::Path {
                    segments,
                    stroke_style,
                    ..
                } => {
                    bytes += segments.capacity() * std::mem::size_of::<PathSegment>();
                    if let Some(style) = stroke_style {
                        bytes += std::mem::size_of::<StrokeStyle>()
                            + style.dash.capacity() * std::mem::size_of::<f32>();
                    }
                }
                DrawOp::GlyphRun { font, text, .. } => {
                    bytes += font.capacity() + text.capacity();
                }
                DrawOp::Image { image, .. } => {
                    bytes += image_estimated_bytes(image, seen);
                }
                DrawOp::TilingPattern { pattern, .. } => {
                    bytes += std::mem::size_of::<TilingPatternData>()
                        + pattern.cell.estimated_op_bytes(seen);
                }
                DrawOp::Shading { shading, .. } => {
                    bytes += std::mem::size_of::<ShadingData>()
                        + shading.stops.capacity() * std::mem::size_of::<(f32, [f32; 4])>();
                }
                DrawOp::Group { ops, .. } => {
                    bytes += Self::ops_estimated_bytes(ops, ops.capacity(), seen);
                }
                DrawOp::SoftMask {
                    mask,
                    transfer,
                    ops,
                    ..
                } => {
                    bytes += mask.estimated_op_bytes(seen);
                    if let Some(transfer) = transfer {
                        bytes += std::mem::size_of_val(&**transfer);
                    }
                    bytes += Self::ops_estimated_bytes(ops, ops.capacity(), seen);
                }
                DrawOp::StencilMask { mask, ops, .. } => {
                    bytes += image_estimated_bytes(mask, seen);
                    bytes += Self::ops_estimated_bytes(ops, ops.capacity(), seen);
                }
                DrawOp::Clip {
                    segments,
                    stroke,
                    ops,
                    ..
                } => {
                    bytes += segments.capacity() * std::mem::size_of::<PathSegment>();
                    if let Some(stroke) = stroke {
                        bytes += std::mem::size_of::<ClipStroke>();
                        if let Some(style) = &stroke.style {
                            bytes += style.dash.capacity() * std::mem::size_of::<f32>();
                        }
                    }
                    bytes += Self::ops_estimated_bytes(ops, ops.capacity(), seen);
                }
            }
        }
        bytes
    }
}

fn image_estimated_bytes(image: &ImageData, seen: &mut std::collections::HashSet<usize>) -> usize {
    let key = Arc::as_ptr(&image.data) as *const () as usize;
    if !seen.insert(key) {
        return 0;
    }
    let mut bytes = std::mem::size_of::<ImageData>() + image.data.capacity();
    if let Some(palette) = &image.palette {
        bytes += palette.capacity() * std::mem::size_of::<[u8; 3]>();
    }
    if let Some(ranges) = &image.mask_ranges {
        bytes += ranges.capacity() * std::mem::size_of::<i64>();
    }
    if let Some(decode) = &image.decode {
        bytes += decode.capacity() * std::mem::size_of::<f32>();
    }
    if let Some(smask) = &image.smask {
        bytes += image_estimated_bytes(smask, seen);
    }
    if let Some(mask) = &image.mask_image {
        bytes += image_estimated_bytes(mask, seen);
    }
    if let Some(matte) = &image.matte {
        bytes += matte.capacity() * std::mem::size_of::<f32>();
    }
    bytes
}

/// The only interface a raster backend needs to implement.
pub trait RenderBackend {
    type Error;

    fn render(&mut self, list: &DisplayList) -> Result<(), Self::Error>;
}

/// A backend that draws nothing.  Useful for parser and layout tests that do
/// not need pixels.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullBackend;

impl RenderBackend for NullBackend {
    type Error = std::convert::Infallible;

    fn render(&mut self, _list: &DisplayList) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_list_renders() {
        let mut backend = NullBackend;
        assert!(backend.render(&DisplayList::default()).is_ok());
    }

    #[test]
    fn order_is_preserved() {
        let mut list = DisplayList::default();
        list.push(DrawOp::GlyphRun {
            font: "F1".into(),
            size: 12.0,
            origin: Point::new(0, 0),
            text: "A".into(),
            bbox: Rect::new(0, 0, 7_000_000, 10_000_000),
            blend: BlendMode::Normal,
        });
        list.push(DrawOp::GlyphRun {
            font: "F1".into(),
            size: 12.0,
            origin: Point::new(10, 0),
            text: "B".into(),
            bbox: Rect::new(10, 0, 17_000_000, 10_000_000),
            blend: BlendMode::Normal,
        });
        assert_eq!(list.ops.len(), 2);
    }

    #[test]
    fn strip_text_removes_runs_and_snapped_outlines_but_keeps_artwork() {
        let mut list = DisplayList::default();
        list.push(DrawOp::GlyphRun {
            font: "F1".into(),
            size: 12.0,
            origin: Point::new(0, 0),
            text: "A".into(),
            bbox: Rect::new(0, 0, 7_000_000, 10_000_000),
            blend: BlendMode::Normal,
        });
        list.push(DrawOp::Path {
            segments: Vec::new(),
            bbox: Rect::ZERO,
            fill: Some([0.0, 0.0, 0.0, 1.0]),
            stroke: None,
            width: 0.0,
            stroke_style: None,
            even_odd: false,
            glyph: Some(GlyphSnap {
                origin: Point::new(0, 0),
                advance: Point::new(7_000_000, 0),
                run: 0,
                size: 12.0,
            }),
            blend: BlendMode::Normal,
        });
        list.push(DrawOp::Path {
            segments: Vec::new(),
            bbox: Rect::new(0, 0, 10_000_000, 10_000_000),
            fill: Some([1.0, 0.0, 0.0, 1.0]),
            stroke: None,
            width: 0.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            blend: BlendMode::Normal,
        });
        list.strip_text();
        assert_eq!(list.ops.len(), 1);
        assert!(matches!(&list.ops[0], DrawOp::Path { glyph: None, .. }));
    }

    #[test]
    fn strip_text_recurses_into_groups_clips_and_masks() {
        let mut list = DisplayList::default();
        list.push(DrawOp::Group {
            alpha: 1.0,
            blend: BlendMode::Normal,
            isolated: false,
            knockout: false,
            ops: vec![DrawOp::GlyphRun {
                font: "F1".into(),
                size: 12.0,
                origin: Point::new(0, 0),
                text: "in group".into(),
                bbox: Rect::ZERO,
                blend: BlendMode::Normal,
            }],
        });
        list.push(DrawOp::Clip {
            bbox: Rect::ZERO,
            segments: Vec::new(),
            even_odd: false,
            stroke: None,
            ops: vec![DrawOp::GlyphRun {
                font: "F1".into(),
                size: 12.0,
                origin: Point::new(0, 0),
                text: "in clip".into(),
                bbox: Rect::ZERO,
                blend: BlendMode::Normal,
            }],
        });
        list.push(DrawOp::SoftMask {
            mask: Arc::new(DisplayList {
                ops: vec![DrawOp::GlyphRun {
                    font: "F1".into(),
                    size: 12.0,
                    origin: Point::new(0, 0),
                    text: "mask text".into(),
                    bbox: Rect::ZERO,
                    blend: BlendMode::Normal,
                }],
            }),
            luminance: true,
            transfer: None,
            backdrop: None,
            ops: vec![DrawOp::Path {
                segments: Vec::new(),
                bbox: Rect::ZERO,
                fill: Some([0.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 0.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                blend: BlendMode::Normal,
            }],
        });
        list.strip_text();
        assert!(matches!(&list.ops[0], DrawOp::Group { ops, .. } if ops.is_empty()));
        assert!(matches!(&list.ops[1], DrawOp::Clip { ops, .. } if ops.is_empty()));
        let mask_text_gone = match &list.ops[2] {
            DrawOp::SoftMask { mask, ops, .. } => mask.ops.is_empty() && ops.len() == 1,
            _ => false,
        };
        assert!(mask_text_gone);
    }

    #[test]
    fn strip_text_leaves_a_shared_pattern_cell_without_text_alone() {
        let cell = Arc::new(DisplayList {
            ops: vec![DrawOp::Path {
                segments: Vec::new(),
                bbox: Rect::ZERO,
                fill: Some([0.0, 0.0, 1.0, 1.0]),
                stroke: None,
                width: 0.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                blend: BlendMode::Normal,
            }],
        });
        let pattern = Arc::new(TilingPatternData {
            cell: Arc::clone(&cell),
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            bbox: [0.0, 0.0, 10.0, 10.0],
            x_step: 10.0,
            y_step: 10.0,
            colored: true,
        });
        let mut list = DisplayList::default();
        list.push(DrawOp::TilingPattern {
            bbox: Rect::ZERO,
            pattern: Arc::clone(&pattern),
            tint: None,
            alpha: 1.0,
            blend: BlendMode::Normal,
        });
        let mut text_cell = (*cell).clone();
        text_cell.ops.push(DrawOp::GlyphRun {
            font: "F1".into(),
            size: 12.0,
            origin: Point::new(0, 0),
            text: "cell text".into(),
            bbox: Rect::ZERO,
            blend: BlendMode::Normal,
        });
        let mut list2 = DisplayList::default();
        list2.push(DrawOp::TilingPattern {
            bbox: Rect::ZERO,
            pattern: Arc::new(TilingPatternData {
                cell: Arc::new(text_cell),
                matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                bbox: [0.0, 0.0, 10.0, 10.0],
                x_step: 10.0,
                y_step: 10.0,
                colored: true,
            }),
            tint: None,
            alpha: 1.0,
            blend: BlendMode::Normal,
        });
        // The text-free list keeps sharing the original Arc.
        let before = Arc::strong_count(&pattern);
        list.strip_text();
        assert_eq!(Arc::strong_count(&pattern), before);
        // The list whose cell carries text gets the cell stripped.
        list2.strip_text();
        match &list2.ops[0] {
            DrawOp::TilingPattern { pattern, .. } => {
                // The text op is gone; the artwork path stays.
                assert_eq!(pattern.cell.ops.len(), 1);
                assert!(matches!(&pattern.cell.ops[0], DrawOp::Path { glyph: None, .. }));
            }
            other => panic!("unexpected op: {other:?}"),
        }
    }

    #[test]
    fn display_bytes_count_a_shared_image_once() {
        let image = Arc::new(ImageData {
            mask_image: None,
            width: 1000,
            height: 250,
            bits_per_component: 8,
            color_space: ImageColorSpace::Rgb,
            filter: ImageFilter::Raw,
            data: Arc::new(vec![0u8; 1_000_000]),
            palette: None,
            mask_ranges: None,
            decode: None,
            image_mask: false,
            smask: None,
            matte: None,
            icc: None,
            interpolate: false,
        });
        let mut list = DisplayList::default();
        for _ in 0..2 {
            list.push(DrawOp::Image {
                bbox: Rect::ZERO,
                image: image.clone(),
                matrix: [0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
                tint: None,
                alpha: 1.0,
                blend: BlendMode::Normal,
            });
        }
        let bytes = list.estimated_bytes();
        assert!(bytes >= 1_000_000);
        assert!(bytes < 1_500_000, "{bytes}");
    }
}
