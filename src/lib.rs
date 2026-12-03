//! L3 — the display list and the render backend boundary.
//!
//! The display list is device-neutral: absolute page coordinates, no DPI, no
//! y-down flip.  A backend receives it after the viewport transform has been
//! applied by the caller.

use std::sync::Arc;

use torcular_layout::{Point, Rect};

pub mod cmyk;
pub mod cmyk_icc;
pub mod cpu;
pub mod icc;

pub use cpu::{
    clear_image_cache, image_cache_budget, image_cache_bytes, prune_image_cache, render,
    render_tile, set_image_cache_budget, type_map, with_cancel_handle, with_image_cache_disabled,
    with_image_decode_cap, with_render_deadline, write_png, write_png_with_speed, CancelHandle,
    RenderError, Viewport,
};
#[cfg(not(target_arch = "wasm32"))]
pub use cpu::render_parallel;

/// The ICC version lcms sees for pdfium's conversion target.  pdfium always
/// converts into a v4 sRGB profile (`cmsCreate_sRGBProfile`), so the default
/// BPC policy keys on this rather than on the source profile: a v2 source
/// still gets compensation on the way to sRGB (cmscnvrt.c:610-618).
pub const SRGB_TARGET_VERSION: u32 = 0x0400_0000;

/// Black point compensation policy for an ICC conversion.
///
/// lcms' default build forces BPC on for a v4 *target* profile under the
/// perceptual or saturation intent (`_cmsLinkProfiles`, cmscnvrt.c:1119-1135);
/// an explicit ExtGState flag still wins either way.  `Default` models the
/// lcms behaviour and the other two model an explicit
/// `/UseBlackPointCompensation` or `/UseBlackPtComp ON|OFF`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Bpc {
    /// Use the target profile's version and the rendering intent to decide.
    #[default]
    Default,
    /// Force black point compensation (a non-absolute intent still applies
    /// the absolute white-point layer instead; lcms clears BPC for intent 3).
    On,
    /// Never compensate, even for a v4 profile under a perceptual intent.
    Off,
}

impl Bpc {
    /// The explicit flag forms of [Bpc]: `true` is [Bpc::On], `false` is
    /// [Bpc::Off].
    pub fn from_flag(flag: bool) -> Self {
        if flag {
            Self::On
        } else {
            Self::Off
        }
    }

    /// Whether a conversion under `intent` into a profile of
    /// `target_version` uses black point compensation.  lcms resolves the
    /// forced flag from the *output* profile of each conversion
    /// (ComputeConversion reads BPC[i], cmscnvrt.c:610-618), so callers pass
    /// the destination's version, never the source's.  Absolute (intent 3)
    /// always resolves false, matching `_cmsLinkProfiles` clearing the flag
    /// there.
    pub fn enabled(self, target_version: u32, intent: u8) -> bool {
        if intent == 3 {
            return false;
        }
        match self {
            Self::Default => target_version >= SRGB_TARGET_VERSION && (intent == 0 || intent == 2),
            Self::On => true,
            Self::Off => false,
        }
    }

    /// A stable cache-key byte: 0 off, 1 on, 2 default.
    pub fn key(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::On => 1,
            Self::Default => 2,
        }
    }
}

impl From<Option<bool>> for Bpc {
    fn from(flag: Option<bool>) -> Self {
        match flag {
            Some(true) => Self::On,
            Some(false) => Self::Off,
            None => Self::Default,
        }
    }
}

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
    /// CCITT Group 3/4 fax data (ISO 32000-1 7.4.6).  `columns` is
    /// `/DecodeParms /Columns` (0 when the entry is absent, in which case the
    /// image width stands in for it, as in pdfium's
    /// `FaxModule::CreateDecoder`, faxmodule.cpp:712).
    Ccitt {
        /// `/K`: negative is Group 4, 0 is one-dimensional Group 3.
        k: i16,
        columns: u16,
        /// `/BlackIs1`: the fax bits are inverted before the image mask
        /// reads them; false keeps the PDF convention of 0 = black.
        black_is_1: bool,
    },
}

/// A three-channel `/ICCBased` profile: a matrix/TRC shaper or a LUT.
/// lcms prefers the LUT tags when a profile carries both, so a parsed LUT
/// wins over the colorant/curve path.
#[derive(Clone, Debug, PartialEq)]
pub enum RgbProfile {
    Matrix(icc::IccTransform),
    Lut(cmyk_icc::RgbLutTransform),
}

impl RgbProfile {
    pub fn apply(&self, rgb: [u8; 3]) -> [u8; 3] {
        match self {
            Self::Matrix(profile) => profile.apply(rgb),
            Self::Lut(profile) => profile.apply(rgb),
        }
    }

    pub fn apply_with_intent(&self, rgb: [u8; 3], intent: u8) -> [u8; 3] {
        match self {
            // A matrix/TRC shaper has no per-intent tables.
            Self::Matrix(profile) => profile.apply(rgb),
            Self::Lut(profile) => profile.apply_with_intent(rgb, intent),
        }
    }

    /// RGB -> sRGB with optional black point compensation.
    pub fn apply_with_options(&self, rgb: [u8; 3], intent: u8, bpc: bool) -> [u8; 3] {
        self.apply_with_policy(rgb, intent, Bpc::from_flag(bpc))
    }

    /// RGB -> sRGB with a [Bpc] policy.
    ///
    /// Both variants own a black point: a LUT profile's comes from its tables,
    /// a matrix/TRC shaper's from the darker colorant through the shaper
    /// (cmssamp.c:64-147).  For the sRGB and D50 shapers that point is zero,
    /// so the policy changes nothing there; it matters for a shaper whose TRC
    /// lifts its black.
    pub fn apply_with_policy(&self, rgb: [u8; 3], intent: u8, bpc: Bpc) -> [u8; 3] {
        match self {
            Self::Matrix(profile) => profile.apply_with_policy(rgb, intent, bpc),
            Self::Lut(profile) => profile.apply_with_policy(rgb, intent, bpc),
        }
    }

    pub fn apply_f32(&self, input: &[f32], intent: u8) -> [u8; 3] {
        match self {
            Self::Matrix(profile) => {
                let sample = |index: usize| {
                    (input.get(index).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u8
                };
                profile.apply([sample(0), sample(1), sample(2)])
            }
            Self::Lut(profile) => profile.apply_f32(input, intent),
        }
    }

    pub fn apply_rgba(&self, rgba: &mut [u8], intent: u8) {
        match self {
            Self::Matrix(profile) => profile.apply_rgba(rgba),
            Self::Lut(profile) => {
                for pixel in rgba.chunks_exact_mut(4) {
                    let rgb = profile.apply_with_intent([pixel[0], pixel[1], pixel[2]], intent);
                    pixel[0] = rgb[0];
                    pixel[1] = rgb[1];
                    pixel[2] = rgb[2];
                }
            }
        }
    }

    /// Applies the transform to a whole RGBA buffer under a [Bpc] policy.
    pub fn apply_rgba_with_policy(&self, rgba: &mut [u8], intent: u8, bpc: Bpc) {
        match self {
            Self::Matrix(profile) => profile.apply_rgba_with_policy(rgba, intent, bpc),
            Self::Lut(profile) => {
                for pixel in rgba.chunks_exact_mut(4) {
                    let rgb =
                        profile.apply_with_policy([pixel[0], pixel[1], pixel[2]], intent, bpc);
                    pixel[..3].copy_from_slice(&rgb);
                }
            }
        }
    }
}

/// A parsed `/ICCBased` profile.  The stream's `/N` selects the variant
/// (ISO 32000-1 Table 67): one channel is a gray kTRC profile, three is an
/// RGB shaper/LUT, four is a CMYK LUT.
#[derive(Clone, Debug, PartialEq)]
pub enum IccProfile {
    Rgb(RgbProfile),
    Cmyk(cmyk_icc::CmykIccTransform),
    Gray(icc::GrayTransform),
    /// A CIE-based `/CalRGB` shaper.  It is not an ICC profile, but it is a
    /// parametric colour transform carried on the same image hook.
    CalRgb(icc::ParametricRgb),
}

impl IccProfile {
    /// Parses a profile by its header's data colour space.  Callers that
    /// already know the component count can keep their per-`N` dispatch;
    /// this trusts the profile itself, which is what a codestream-embedded
    /// profile exposes.
    pub fn parse(data: &[u8]) -> Option<Self> {
        match data.get(16..20)? {
            b"GRAY" => icc::GrayTransform::parse(data).map(Self::Gray),
            b"RGB " => {
                if let Some(lut) = cmyk_icc::RgbLutTransform::parse(data) {
                    if lut.has_forward() {
                        return Some(Self::Rgb(RgbProfile::Lut(lut)));
                    }
                }
                icc::IccTransform::parse(data).map(|profile| Self::Rgb(RgbProfile::Matrix(profile)))
            }
            b"CMYK" => cmyk_icc::CmykIccTransform::parse(data).map(Self::Cmyk),
            _ => None,
        }
    }

    /// Converts device components of this profile's colour space to sRGB
    /// (0..1 channels), honouring the rendering intent and the [Bpc] policy.
    /// `None` for a transform that is not an ICC device->PCS profile.
    pub fn convert_components(&self, components: &[f32], intent: u8, bpc: Bpc) -> Option<[f32; 4]> {
        let channel = |index: usize| {
            components
                .get(index)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0)
        };
        let byte = |value: f32| (value * 255.0).round() as u8;
        let rgba = |rgb: [u8; 3]| {
            [
                f32::from(rgb[0]) / 255.0,
                f32::from(rgb[1]) / 255.0,
                f32::from(rgb[2]) / 255.0,
                1.0,
            ]
        };
        match self {
            Self::Gray(profile) => Some(rgba(profile.apply_with_policy(
                byte(channel(0)),
                intent,
                bpc,
            ))),
            Self::Rgb(profile) => Some(rgba(profile.apply_with_policy(
                [byte(channel(0)), byte(channel(1)), byte(channel(2))],
                intent,
                bpc,
            ))),
            Self::Cmyk(profile) => Some(rgba(profile.apply_with_policy(
                [
                    byte(channel(0)),
                    byte(channel(1)),
                    byte(channel(2)),
                    byte(channel(3)),
                ],
                intent,
                bpc,
            ))),
            Self::CalRgb(_) => None,
        }
    }
}

/// An ICC profile carried inside the image codestream.  PDF `/ColorSpace` is
/// authoritative when present (ISO 32000-1 Table 89), so callers use this
/// only when an image has no `/ColorSpace`.
pub fn embedded_icc(filter: &ImageFilter, data: &[u8]) -> Option<Arc<IccProfile>> {
    match filter {
        ImageFilter::Dct => {
            let mut decoder = jpeg_decoder::Decoder::new(data);
            decoder.read_info().ok()?;
            let profile = decoder.icc_profile()?;
            IccProfile::parse(&profile).map(Arc::new)
        }
        ImageFilter::Jpx => {
            let settings = hayro_jpeg2000::DecodeSettings::default();
            let jpx = hayro_jpeg2000::Image::new(data, &settings).ok()?;
            let profile = match jpx.color_space() {
                hayro_jpeg2000::ColorSpace::Icc { profile, .. } => profile,
                _ => return None,
            };
            IccProfile::parse(profile).map(Arc::new)
        }
        _ => None,
    }
}

/// The colour space a JPX codestream declares for itself, used when an
/// image dictionary has no `/ColorSpace` and the codestream carries no ICC
/// profile (ISO 32000-1 Table 89 makes `/ColorSpace` optional for JPX).  The
/// `colr` box is part of the JP2 container; a raw codestream has none and
/// hayro reports `Unknown`, so the component count decides there.
pub fn jpx_color_space(data: &[u8]) -> Option<ImageColorSpace> {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(data, &settings).ok()?;
    Some(match jpx.color_space() {
        hayro_jpeg2000::ColorSpace::Gray => ImageColorSpace::Gray,
        hayro_jpeg2000::ColorSpace::RGB => ImageColorSpace::Rgb,
        hayro_jpeg2000::ColorSpace::CMYK => ImageColorSpace::Cmyk,
        hayro_jpeg2000::ColorSpace::Icc {
            profile,
            num_channels,
        } => match profile.get(16..20) {
            Some(b"GRAY") => ImageColorSpace::Gray,
            Some(b"RGB ") => ImageColorSpace::Rgb,
            Some(b"CMYK") => ImageColorSpace::Cmyk,
            _ => match num_channels {
                1 => ImageColorSpace::Gray,
                4 => ImageColorSpace::Cmyk,
                _ => ImageColorSpace::Rgb,
            },
        },
        hayro_jpeg2000::ColorSpace::Unknown { num_channels } => match num_channels {
            1 => ImageColorSpace::Gray,
            4 => ImageColorSpace::Cmyk,
            _ => ImageColorSpace::Rgb,
        },
    })
}

/// An image XObject ready for the renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageData {
    /// Samples are CIE Lab (L 0..100, a/b -128..127) rather than RGB.
    pub lab: bool,
    pub width: u32,
    pub height: u32,
    pub bits_per_component: u8,
    pub color_space: ImageColorSpace,
    pub filter: ImageFilter,
    pub data: Arc<Vec<u8>>,
    /// RGB palette for an `/Indexed` image, one entry per sample value.
    pub palette: Option<Arc<Vec<[u8; 3]>>>,
    /// CMYK tints for an /Indexed image whose base space is DeviceCMYK.
    pub cmyk_palette: Option<Arc<Vec<[u8; 4]>>>,
    /// The `/ICCBased` profile behind an `/Indexed` image's CMYK base space.
    /// A CMYK group whose own profile differs links each palette tint through
    /// the PCS instead of assuming the device CMYK space.
    pub cmyk_palette_icc: Option<Arc<IccProfile>>,
    /// The ICC profile behind an `/Indexed` image's RGB (or gray) base space.
    /// `palette` holds the parse-time conversion under intent 0 / BPC off;
    /// `palette_src` keeps the source components so the renderer converts a
    /// palette entry under the paint-time intent/BPC instead.
    pub palette_icc: Option<Arc<IccProfile>>,
    /// The source components behind `palette`, four bytes per entry in the
    /// base profile's colour space.  Only an intent/BPC-sensitive base space
    /// fills this.
    pub palette_src: Option<Arc<Vec<[u8; 4]>>>,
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
    /// `/ICCBased` profile applied while decoding: a matrix/TRC RGB profile
    /// or a four-channel CMYK LUT profile.
    pub icc: Option<Arc<IccProfile>>,
    /// `/Interpolate true`: sample bilinearly when magnifying.  Without it
    /// magnification samples the nearest source pixel; minification is
    /// area-averaged either way (pdfium `CStretchEngine::WeightTable`).
    pub interpolate: bool,
}

/// One pass of an isolated CMYK group's content.
///
/// The group is interpreted twice into RGB buffers so that the ordinary RGB
/// blend functions compute ISO 32000-1 11.3.4's subtractive blend and
/// 11.3.5.3's K rule; a DeviceCMYK image's samples are complemented per pass
/// exactly like a DeviceCMYK colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InkPass {
    /// Complemented C, M and Y painted as R, G and B.
    Cmy,
    /// Complemented K painted as grey.
    K,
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
        /// Row 0 is the domain's y minimum (a type 1 function shading samples
        /// the domain bottom-up); a mesh rasterises with row 0 at the top of
        /// its bounds instead.
        bottom_up: bool,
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
    /// The CMYK components behind `stops`, for an isolated CMYK group's ink
    /// passes.  Only a DeviceCMYK shading fills this; `stops` holds the RGB
    /// conversion of the same samples.
    pub cmyk_stops: Option<Arc<Vec<[f32; 4]>>>,
    /// `/Background` before conversion to RGB.
    pub cmyk_background: Option<[f32; 4]>,
    /// A type 1 or mesh shading's CMYK components, four bytes per pixel in
    /// the same row order as `ShadingKind::Sampled::pixels`.  A mesh fills
    /// this in the same rasterisation pass as the RGBA texture, so both
    /// buffers follow identical subdivision and coverage.
    pub cmyk_pixels: Option<Arc<Vec<u8>>>,
    /// The `/ICCBased` profile behind the shading's colour space, if any.
    /// When it differs from the group's profile the interpreter links the
    /// samples through the PCS before painting an ink pass.
    pub icc: Option<Arc<IccProfile>>,
    /// Source components behind `stops` (axial/radial) or `pixels`
    /// (type 1 and mesh) for a shading whose conversion depends on the
    /// rendering intent or BPC (an ICC LUT space, possibly reached through
    /// Indexed/Separation/DeviceN).  The samples are re-converted at paint
    /// time when the state differs from the parse-time intent 0 / BPC off.
    pub source: Option<ShadingSource>,
}

/// The intent/BPC-sensitive source of a shading's samples.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadingSource {
    /// The ICC profile the components belong to.
    pub profile: Arc<IccProfile>,
    /// One padded component quadruple per stop, in source order.  Empty for
    /// a sampled or mesh shading.
    pub stops: Arc<Vec<[f32; 4]>>,
    /// `/Background` in the same components.
    pub background: Option<[f32; 4]>,
    /// Four source bytes per pixel for a type 1 or mesh shading, in the row
    /// order of [ShadingKind::Sampled::pixels].  `None` for an axial/radial
    /// shading and when a texture exceeds the source-retention limit (its
    /// pixels then stay at the parse-time conversion).
    pub pixels: Option<Arc<Vec<u8>>>,
}

impl ShadingData {
    /// Whether an ink pass can repaint this shading from its CMYK samples.
    pub fn ink_supported(&self) -> bool {
        self.cmyk_stops.is_some() || self.cmyk_pixels.is_some()
    }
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
    /// pdfium splits object->device into an isotropic scale S and a residual
    /// shape, strokes in the isotropic space and then distorts the pen with
    /// the residual (`cfx_agg_devicedriver.cpp:1656-1676`).  The residual is in
    /// page space and only set when the scale is non-uniform; the width is
    /// then in the isotropic space (page / S).
    pub residual: Option<[f32; 6]>,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            cap: StrokeCap::Butt,
            join: StrokeJoin::Miter,
            miter_limit: 10.0,
            dash: Vec::new(),
            residual: None,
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
        /// pdfium's fill_options.rect_aa for this path.  A Type3 CharProc is
        /// rendered with it set (cpdf_renderstatus.cpp:1043), which keeps a
        /// filled rectangle antialiased instead of snapping its edges to
        /// whole pixels; every other fill leaves it clear.
        rect_aa: bool,
        /// The graphics-state blend mode.  Per ISO 32000 the marking
        /// operation blends against the current backdrop directly — the
        /// enclosing group buffer — not against a fresh isolated group.
        blend: BlendMode,
    },
    /// A fill-only glyph rasterised by FreeType at device resolution.
    /// `linear` maps em units to page space and `origin` is the glyph's
    /// baseline origin; the renderer concatenates its viewport transform and
    /// blits the LCD bitmap with pdfium's gamma-adjusted blend.
    Glyph {
        face: Arc<Vec<u8>>,
        face_index: u32,
        gid: u32,
        hinted: bool,
        /// Multiple-master weight for a generic substitute face, in the
        /// thousands pdfium uses (AdjustVariationParams); 0 leaves the axis
        /// at its default.  Ignored by faces without variation axes.
        mm_weight: i32,
        /// Multiple-master width: the glyph's advance in thousandths of an em,
        /// which the design solver matches (AdjustVariationParams).
        mm_width: f64,
        linear: [f32; 4],
        origin: Point,
        fill: [f32; 4],
        bbox: Rect,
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
        /// Which ink pass of an isolated CMYK group this op belongs to.  Only
        /// a DeviceCMYK image can carry one; the renderer complements its
        /// samples instead of converting them to RGB.
        ink: Option<InkPass>,
        /// The rendering intent ("ri") in force at Do; selects the ICC LUT
        /// when the image carries a CMYK /ICCBased profile.
        intent: u8,
        /// Black point compensation in force at Do: `None` is the lcms
        /// default (v4 perceptual/saturation compensate), `Some` is an
        /// explicit /UseBlackPointCompensation or /UseBlackPtComp.
        bpc: Option<bool>,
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
        /// `/Group /CS` names a one-component space and the group is
        /// isolated: its buffer is converted to grey before compositing
        /// (ISO 32000-1 11.4.7).  Non-isolated groups ignore /CS.
        gray: bool,
        ops: Vec<DrawOp>,
    },
    /// A transparency group whose /CS is DeviceCMYK, blended in CMYK
    /// (ISO 32000-1 11.4.7; 11.3.4 for the complemented blend, 11.3.5.3 for
    /// the nonseparable modes).  The interpreter records the group twice:
    /// once painting the complement of C, M and Y as R, G and B, once
    /// painting the complement of K as grey, so that the ordinary RGB blend
    /// functions compute the subtractive blend.  The renderer combines the
    /// two passes into CMYK tints, converts them to RGB (through the group's
    /// `/ICCBased` profile when it has one) and composites the result with
    /// `alpha` and `blend`.
    CmykGroup {
        /// Constant alpha applied once to the combined buffer.
        alpha: f32,
        blend: BlendMode,
        /// Complemented C, M and Y painted as R, G and B.
        cmy: Vec<DrawOp>,
        /// Complemented K painted as grey.
        k: Vec<DrawOp>,
        /// The `/ICCBased` profile behind a CMYK group /CS, if any.  The
        /// combined tints convert through it instead of the device table.
        icc: Option<Arc<IccProfile>>,
        /// The rendering intent in force where the group's form was invoked;
        /// selects the ICC LUT used to combine the two passes.
        intent: u8,
        /// Black point compensation in force where the group's form was
        /// invoked; `None` is the lcms default.  Applies to the ICC
        /// conversion of the combined tints.
        bpc: Option<bool>,
    },
    /// A soft-masked group.  `mask` is a display list rendered to a mask.
    SoftMask {
        mask: Arc<DisplayList>,
        luminance: bool,
        /// pdfium masks one page object at a time and then composites the
        /// masked result with that object's blend mode
        /// (cpdf_renderstatus.cpp:773-804).
        blend: BlendMode,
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
            Self::GlyphRun { bbox, .. } | Self::Glyph { bbox, .. } => *bbox,
            Self::Group { .. } | Self::CmykGroup { .. } | Self::SoftMask { .. } => Rect::ZERO,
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
                DrawOp::Glyph { face, .. } => {
                    bytes += face.capacity() * std::mem::size_of::<u8>();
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
                DrawOp::CmykGroup { cmy, k, .. } => {
                    bytes += Self::ops_estimated_bytes(cmy, cmy.capacity(), seen);
                    bytes += Self::ops_estimated_bytes(k, k.capacity(), seen);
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
    fn a_jpx_colr_profile_is_extracted() {
        let data = include_bytes!("../tests/fixtures/embedded-icc-gray.jp2");
        let profile = embedded_icc(&ImageFilter::Jpx, data).expect("embedded profile");
        assert!(matches!(profile.as_ref(), IccProfile::Gray(_)));
    }

    #[test]
    fn a_cmyk_jpx_colr_profile_is_extracted() {
        // A JP2 colr box may carry a full ICC profile (method 2) for a
        // four-component codestream; embedded_icc must classify it from the
        // profile header rather than the codestream's sample count.
        let data = include_bytes!("../tests/fixtures/embedded-icc-cmyk.jp2");
        let profile = embedded_icc(&ImageFilter::Jpx, data).expect("embedded profile");
        assert!(matches!(profile.as_ref(), IccProfile::Cmyk(_)));
    }

    #[test]
    fn a_jpx_colr_without_icc_names_its_device_space() {
        // A JP2 `colr` box may carry an enumerated space instead of a
        // profile; without a `/ColorSpace` in the image dictionary this is
        // the only colour definition the file has.
        let gray = include_bytes!("../tests/fixtures/jpx-gray.jp2");
        assert_eq!(jpx_color_space(gray), Some(ImageColorSpace::Gray));
        let rgb = include_bytes!("../tests/fixtures/jpx-rgb.jp2");
        assert_eq!(jpx_color_space(rgb), Some(ImageColorSpace::Rgb));
    }

    #[test]
    fn a_jpeg_app2_profile_is_extracted() {
        let data = include_bytes!("../tests/fixtures/embedded-icc-gray.jpg");
        let profile = embedded_icc(&ImageFilter::Dct, data).expect("embedded profile");
        assert!(matches!(profile.as_ref(), IccProfile::Gray(_)));
    }

    #[test]
    fn display_bytes_count_a_shared_image_once() {
        let image = Arc::new(ImageData {
            lab: false,
            mask_image: None,
            width: 1000,
            height: 250,
            bits_per_component: 8,
            color_space: ImageColorSpace::Rgb,
            filter: ImageFilter::Raw,
            data: Arc::new(vec![0u8; 1_000_000]),
            palette: None,
            cmyk_palette: None,
            cmyk_palette_icc: None,
            palette_icc: None,
            palette_src: None,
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
                ink: None,
                intent: 0,
                bpc: None,
                alpha: 1.0,
                blend: BlendMode::Normal,
            });
        }
        let bytes = list.estimated_bytes();
        assert!(bytes >= 1_000_000);
        assert!(bytes < 1_500_000, "{bytes}");
    }
}
