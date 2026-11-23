//! Matrix/TRC ICC profile support.
//!
//! PDF `/ICCBased` colour spaces often carry a small matrix-shaper profile:
//! XYZ colorants plus per-channel tone curves.  This is the same model lcms
//! uses for those profiles, so applying it here reproduces pdfium's colour
//! management without linking a C library.

#[path = "lut.rs"]
pub(crate) mod lut;
#[path = "rgb_lut.rs"]
pub mod rgb_lut;

pub use rgb_lut::RgbLutTransform;

use crate::icc::lut::compensate_black_xyz;
use crate::{Bpc, SRGB_TARGET_VERSION};

/// D50-adapted linear sRGB matrix (Bradford adaptation), as used by lcms.
#[allow(clippy::excessive_precision)]
const D50_TO_SRGB: [[f32; 3]; 3] = [
    [3.133_856_1, -1.616_866_7, -0.490_614_6],
    [-0.978_768_4, 1.916_141_5, 0.033_454_0],
    [0.071_945_3, -0.228_991_4, 1.405_242_7],
];

#[derive(Clone, Debug, PartialEq)]
enum ToneCurve {
    Gamma(f32),
    Table(Vec<f32>),
}

impl ToneCurve {
    fn linearize(&self, value: u8) -> f32 {
        self.eval(f32::from(value) / 255.0)
    }

    /// Evaluates the curve at a normalised input.  `linearize` is the 8-bit
    /// entry point; the black point needs the curve at zero.
    fn eval(&self, input: f32) -> f32 {
        match self {
            Self::Gamma(gamma) => input.powf(*gamma),
            Self::Table(table) => {
                if table.is_empty() {
                    input
                } else if table.len() == 1 {
                    table[0]
                } else {
                    let position = input * (table.len() - 1) as f32;
                    let index = (position as usize).min(table.len() - 2);
                    let fraction = position - index as f32;
                    table[index] * (1.0 - fraction) + table[index + 1] * fraction
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IccTransform {
    curves: [ToneCurve; 3],
    /// Columns are the profile's rXYZ, gXYZ and bXYZ colorants.
    matrix: [[f32; 3]; 3],
    /// D50 XYZ black point for intents 0/1/2, as `BlackPointAsDarkerColorant`
    /// returns it for a matrix shaper (cmssamp.c:64-147).  Zero for the sRGB
    /// and D50 profiles; a shaper whose TRC lifts its black has a non-zero
    /// point, and BPC then changes the output.  lcms routes the point through
    /// a 16-bit Lab2 transform, so its value can differ from this one by
    /// about 1e-5 XYZ.
    black: [f32; 3],
}

/// The sRGB encode table is profile-independent; build it once per process.
const ENCODE_STEPS: usize = 1 << 18;

struct SrgbTables {
    encode: Box<[u8]>,
    /// One bit per bucket: set when the neighbouring buckets round to the
    /// same byte, so the bucket can be answered from `encode` alone.
    flat: Box<[u8]>,
}

static SRGB_TABLES: std::sync::OnceLock<SrgbTables> = std::sync::OnceLock::new();

fn srgb_tables() -> &'static SrgbTables {
    SRGB_TABLES.get_or_init(|| {
        let mut encode = vec![0u8; ENCODE_STEPS + 1];
        for (index, slot) in encode.iter_mut().enumerate() {
            *slot = encode_srgb(index as f32 / ENCODE_STEPS as f32);
        }
        let mut flat = vec![0u8; (ENCODE_STEPS + 1).div_ceil(8)];
        for index in 1..ENCODE_STEPS {
            let value = encode[index];
            if encode[index - 1] == value && encode[index + 1] == value {
                flat[index >> 3] |= 1 << (index & 7);
            }
        }
        SrgbTables {
            encode: encode.into_boxed_slice(),
            flat: flat.into_boxed_slice(),
        }
    })
}

impl IccTransform {
    /// Parse a matrix/TRC profile.  Other profile classes return `None` and
    /// the caller keeps its existing colour-space fallback.
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 132 || &data[36..40] != b"acsp" {
            return None;
        }
        let tag_count = read_u32(data, 128)? as usize;
        if tag_count == 0 || 132 + tag_count * 12 > data.len() {
            return None;
        }
        let mut colorants: [Option<[f32; 3]>; 3] = [None, None, None];
        let mut curves: [Option<ToneCurve>; 3] = [None, None, None];
        for index in 0..tag_count {
            let entry = 132 + index * 12;
            let signature = data.get(entry..entry + 4)?;
            let offset = read_u32(data, entry + 4)? as usize;
            let size = read_u32(data, entry + 8)? as usize;
            let end = offset.checked_add(size)?;
            let tag = data.get(offset..end)?;
            let slot = match signature {
                b"rXYZ" => Some(0),
                b"gXYZ" => Some(1),
                b"bXYZ" => Some(2),
                b"rTRC" => Some(0),
                b"gTRC" => Some(1),
                b"bTRC" => Some(2),
                _ => None,
            };
            let Some(slot) = slot else {
                continue;
            };
            if signature[1] == b'X' {
                colorants[slot] = parse_xyz(tag);
            } else {
                curves[slot] = parse_curve(tag);
            }
        }
        // All three colorants and all three curves are required for a
        // matrix-shaper profile.
        if colorants.iter().any(Option::is_none) || curves.iter().any(Option::is_none) {
            return None;
        }
        let [r, g, b] = colorants.map(Option::unwrap);
        let matrix = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
        Some(Self::with_matrix(curves.map(Option::unwrap), matrix))
    }

    /// Builds a shaper and derives its black point.  The shaper itself has no
    /// per-intent tables, and BPC keys on the conversion target (pdfium's v4
    /// sRGB), so the source profile's version does not enter the transform.
    fn with_matrix(curves: [ToneCurve; 3], matrix: [[f32; 3]; 3]) -> Self {
        let mut transform = Self {
            curves,
            matrix,
            black: [0.0; 3],
        };
        transform.black = transform.detect_black_point();
        transform
    }

    /// Device RGB -> sRGB with no black point compensation, which is what
    /// pdfium asks lcms for (`cmsCreateTransform(..., INTENT_PERCEPTUAL, 0)`,
    /// core/fxcodec/icc/icc_transform.cpp:113-117).  For the sRGB and D50
    /// profiles this equals every [Bpc] policy: their black point is zero.
    pub fn apply(&self, rgb: [u8; 3]) -> [u8; 3] {
        self.apply_with_policy(rgb, 0, Bpc::Off)
    }

    /// Device RGB -> sRGB under a [Bpc] policy.
    ///
    /// The shaper's pipeline is device -> TRC -> colorant matrix -> D50 XYZ;
    /// a compensating layer then maps the detected black point to the
    /// destination's (sRGB/D50, which is zero) and D50 to D50, exactly lcms'
    /// `ComputeBlackPointCompensation` (cmscnvrt.c:169-199, applied in
    /// AddConversion as the XYZ -> XYZ stage of the link).
    pub fn apply_with_policy(&self, rgb: [u8; 3], intent: u8, bpc: Bpc) -> [u8; 3] {
        let xyz = self.xyz_with_policy(rgb, intent, bpc);
        let mut out = [0u8; 3];
        for (channel, value) in out.iter_mut().enumerate() {
            let linear_srgb = D50_TO_SRGB[channel][0] * xyz[0]
                + D50_TO_SRGB[channel][1] * xyz[1]
                + D50_TO_SRGB[channel][2] * xyz[2];
            *value = encode_srgb(linear_srgb);
        }
        out
    }

    /// Device RGB -> D50 XYZ (0..1), after the optional BPC layer.
    fn xyz_with_policy(&self, rgb: [u8; 3], intent: u8, bpc: Bpc) -> [f32; 3] {
        let linear = [
            self.curves[0].linearize(rgb[0]),
            self.curves[1].linearize(rgb[1]),
            self.curves[2].linearize(rgb[2]),
        ];
        let mut xyz = [0.0f32; 3];
        for (row, value) in xyz.iter_mut().enumerate() {
            *value = self.matrix[row][0] * linear[0]
                + self.matrix[row][1] * linear[1]
                + self.matrix[row][2] * linear[2];
        }
        if bpc.enabled(SRGB_TARGET_VERSION, intent) {
            // The destination is sRGB on the D50 PCS, whose black point is
            // zero (cmsDetectDestinationBlackPoint on a matrix shaper falls
            // back to its darker colorant, cmssamp.c:437-439).  lcms keys the
            // force on that destination's version, so the source's own
            // version does not matter here.
            compensate_black_xyz(xyz, self.black, [0.0; 3])
        } else {
            xyz
        }
    }

    /// lcms `BlackPointAsDarkerColorant` for a matrix shaper: the darker
    /// colorant (0,0,0) through the shaper, Lab lightness clipped to [0, 50]
    /// with the chroma kept, converted back to D50 XYZ (cmssamp.c:64-147).
    fn detect_black_point(&self) -> [f32; 3] {
        let linear = [
            self.curves[0].eval(0.0),
            self.curves[1].eval(0.0),
            self.curves[2].eval(0.0),
        ];
        let mut xyz = [0.0f32; 3];
        for (row, value) in xyz.iter_mut().enumerate() {
            *value = self.matrix[row][0] * linear[0]
                + self.matrix[row][1] * linear[1]
                + self.matrix[row][2] * linear[2];
        }
        clip_black_point(xyz)
    }

    /// Applies the transform to a whole RGBA buffer with no black point
    /// compensation, i.e. the [Bpc::Off] policy; see [apply](Self::apply).
    ///
    /// `apply` evaluates six `powf` calls per pixel (three input tone curves
    /// and three sRGB encodes).  Image decode does not need that: the input
    /// is 8-bit, so each tone curve becomes a 256-entry table, and the
    /// channel-independent sRGB encode becomes one 16-bit table.  The
    /// per-pixel work is then three lookups, a 3x3 matrix and three table
    /// lookups.
    pub fn apply_rgba(&self, rgba: &mut [u8]) {
        let mut linear = [[0.0f32; 256]; 3];
        for (channel, curve) in self.curves.iter().enumerate() {
            for (value, slot) in linear[channel].iter_mut().enumerate() {
                *slot = curve.linearize(value as u8);
            }
        }
        let tables = srgb_tables();
        let encode = &tables.encode;
        let flat = &tables.flat;
        let index_of = |linear_srgb: f32| {
            // Positive values only; truncating after +0.5 avoids a libm
            // `roundf` call in the per-channel inner loop.
            (linear_srgb.clamp(0.0, 1.0) * ENCODE_STEPS as f32 + 0.5) as usize
        };
        let encode_exact = |linear_srgb: f32| -> u8 {
            let index = index_of(linear_srgb);
            // A flat bucket has the same byte at its two neighbours, so every
            // value in it rounds there too.  Boundary buckets use the exact
            // formula, which keeps the LUT lossless.
            if index < ENCODE_STEPS && flat[index >> 3] & (1 << (index & 7)) != 0 {
                return encode[index];
            }
            encode_srgb(linear_srgb)
        };
        let mut combined = [[0.0f32; 3]; 3];
        for (row, out) in combined.iter_mut().enumerate() {
            for (column, slot) in out.iter_mut().enumerate() {
                *slot = D50_TO_SRGB[row][0] * self.matrix[0][column]
                    + D50_TO_SRGB[row][1] * self.matrix[1][column]
                    + D50_TO_SRGB[row][2] * self.matrix[2][column];
            }
        }
        // Split the matrix pass from the table pass in small blocks: the
        // matrix loop has no data-dependent lookups and can be scheduled by
        // the compiler, while the encode pass keeps the table hot.
        const CHUNK: usize = 1024;
        let mut values = [[0.0f32; 3]; CHUNK];
        for chunk in rgba.chunks_mut(CHUNK * 4) {
            let pixels = chunk.as_chunks_mut::<4>().0;
            for (index, pixel) in pixels.iter().enumerate() {
                let r = linear[0][usize::from(pixel[0])];
                let g = linear[1][usize::from(pixel[1])];
                let b = linear[2][usize::from(pixel[2])];
                values[index][0] = combined[0][0] * r + combined[0][1] * g + combined[0][2] * b;
                values[index][1] = combined[1][0] * r + combined[1][1] * g + combined[1][2] * b;
                values[index][2] = combined[2][0] * r + combined[2][1] * g + combined[2][2] * b;
            }
            for (index, pixel) in pixels.iter_mut().enumerate() {
                for channel in 0..3 {
                    pixel[channel] = encode_exact(values[index][channel]);
                }
            }
        }
    }

    /// Applies the transform to a whole RGBA buffer under a [Bpc] policy.
    ///
    /// The compensating layer is a diagonal XYZ matrix, so the matrix pass
    /// above cannot be pre-folded with the colorant matrix.  When the policy
    /// leaves the layer out (the usual case: the shaper's black point is
    /// zero) this delegates to the table path, which stays byte-identical to
    /// [apply](Self::apply).
    pub fn apply_rgba_with_policy(&self, rgba: &mut [u8], intent: u8, bpc: Bpc) {
        if !bpc.enabled(SRGB_TARGET_VERSION, intent) || self.black == [0.0; 3] {
            self.apply_rgba(rgba);
            return;
        }
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let rgb = self.apply_with_policy([pixel[0], pixel[1], pixel[2]], intent, bpc);
            pixel[..3].copy_from_slice(&rgb);
        }
    }
}

fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        data.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

fn read_i32(data: &[u8], offset: usize) -> Option<i32> {
    Some(i32::from_be_bytes(
        data.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

fn parse_xyz(tag: &[u8]) -> Option<[f32; 3]> {
    if tag.get(..4)? != b"XYZ " {
        return None;
    }
    Some([
        read_i32(tag, 8)? as f32 / 65_536.0,
        read_i32(tag, 12)? as f32 / 65_536.0,
        read_i32(tag, 16)? as f32 / 65_536.0,
    ])
}

fn parse_curve(tag: &[u8]) -> Option<ToneCurve> {
    if tag.get(..4)? != b"curv" {
        return None;
    }
    let count = read_u32(tag, 8)? as usize;
    match count {
        0 => Some(ToneCurve::Gamma(1.0)),
        1 => {
            let gamma = u16::from_be_bytes(tag.get(12..14)?.try_into().ok()?) as f32 / 256.0;
            Some(ToneCurve::Gamma(if gamma > 0.0 { gamma } else { 1.0 }))
        }
        _ => {
            let mut table = Vec::with_capacity(count);
            for index in 0..count {
                let value =
                    u16::from_be_bytes(tag.get(12 + index * 2..14 + index * 2)?.try_into().ok()?);
                table.push(f32::from(value) / 65_535.0);
            }
            Some(ToneCurve::Table(table))
        }
    }
}

/// The sRGB chromaticities pdfium's CalRGB conversion normalises against
/// (cpdf_colorspace.cpp XYZ_to_sRGB_WhitePoint: {Rx,Ry}={0.64,0.33},
/// {Gx,Gy}={0.30,0.60}, {Bx,By}={0.15,0.06}).
const SRGB_PRIMARIES_XYZ: [[f32; 3]; 3] =
    [[0.64, 0.30, 0.15], [0.33, 0.60, 0.06], [0.03, 0.10, 0.79]];

fn mat_vec(m: &[[f32; 3]; 3], v: &[f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat_inverse(m: &[[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < f32::EPSILON {
        return None;
    }
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) / det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
        ],
        [
            -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) / det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) / det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) / det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
        ],
    ])
}

/// A parametric CalRGB colour space ported from pdfium's native conversion
/// (CPDF_CalRGB::GetRGB + XYZ_to_sRGB_WhitePoint, cpdf_colorspace.cpp):
/// input gamma linearisation, XYZ through /Matrix, then the primaries
/// normalised against the space's white point and the sRGB transfer.  No
/// Bradford step — pdfium folds the white point into the per-primary
/// scalars; the encode runs through a 1023-entry sRGB table there and
/// through the piecewise formula here (within one level).  BlackPoint is
/// parsed but never applied, matching pdfium.
#[derive(Clone, Debug, PartialEq)]
pub struct ParametricRgb {
    /// rgb_xyz⁻¹ x Diag(rgb_xyz⁻¹ x white_point), the combined XYZ->linear
    /// sRGB matrix.
    combined: [[f32; 3]; 3],
    /// The /Gamma linearisation per channel (identity when absent — pdfium
    /// reads "Gamma" as an ARRAY only, a scalar gamma stays 1).
    gamma: [f32; 3],
}

impl ParametricRgb {
    /// Builds the transform from the CalRGB dict parameters.  A white point
    /// failing pdfium's GetWhitePoint check (`Xw > 0 && Yw == 1 && Zw > 0`)
    /// returns `None` and the caller falls back to plain sRGB.
    pub fn cal_rgb(
        white_point: [f64; 3],
        gamma: [f64; 3],
        matrix: Option<[[f64; 3]; 3]>,
    ) -> Option<Self> {
        let [wx, wy, wz] = white_point;
        if !(wx > 0.0 && wy == 1.0 && wz > 0.0) {
            return None;
        }
        let gamma = if gamma.iter().any(|value| *value < 0.0) {
            [1.0; 3]
        } else {
            gamma.map(|value| value as f32)
        };
        let rgb_xyz_inv = mat_inverse(&SRGB_PRIMARIES_XYZ)?;
        let scalars = mat_vec(&rgb_xyz_inv, &[wx as f32, wy as f32, wz as f32]);
        // M = rgb_xyz x Diag(scalars); the /Matrix maps the linearised
        // components to XYZ first, so combined = M⁻¹ x /Matrix.
        let mut m = SRGB_PRIMARIES_XYZ;
        for column in 0..3 {
            for row in 0..3 {
                m[row][column] *= scalars[column];
            }
        }
        let m_inv = mat_inverse(&m)?;
        let combined = match matrix {
            None => m_inv,
            Some(matrix) => {
                let mut product = [[0.0f32; 3]; 3];
                for (r, out_row) in product.iter_mut().enumerate() {
                    for (c, value) in out_row.iter_mut().enumerate() {
                        *value = m_inv[r][0] * (matrix[0][c] as f32)
                            + m_inv[r][1] * (matrix[1][c] as f32)
                            + m_inv[r][2] * (matrix[2][c] as f32);
                    }
                }
                product
            }
        };
        Some(Self { combined, gamma })
    }

    /// Linearised CalRGB components -> encoded sRGB, each in [0, 1].
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let xyz = [
            rgb[0].clamp(0.0, 1.0).powf(self.gamma[0]),
            rgb[1].clamp(0.0, 1.0).powf(self.gamma[1]),
            rgb[2].clamp(0.0, 1.0).powf(self.gamma[2]),
        ];
        let linear = mat_vec(&self.combined, &xyz);
        [
            encode_srgb_value(linear[0]),
            encode_srgb_value(linear[1]),
            encode_srgb_value(linear[2]),
        ]
    }
}

/// CIE Lab (L 0..100, a*/b* -128..127) -> encoded sRGB, the same D65
/// approximation pdfium's `CPDF_LabCS::GetRGB` uses (cpdf_colorspace.cpp:
/// the hardcoded 0.957/1.0889 axis factors, plain sRGB matrix and encode).
pub fn lab_to_srgb(lightness: f32, astar: f32, bstar: f32) -> [f32; 3] {
    let m = (lightness + 16.0) / 116.0;
    let l = m + astar / 500.0;
    let n = m - bstar / 200.0;
    let x = if l < 0.2069 {
        0.957 * 0.12842 * (l - 0.1379)
    } else {
        0.957 * l * l * l
    };
    let y = if m < 0.2069 {
        0.12842 * (m - 0.1379)
    } else {
        m * m * m
    };
    let z = if n < 0.2069 {
        1.0889 * 0.12842 * (n - 0.1379)
    } else {
        1.0889 * n * n * n
    };
    let linear = [
        3.2410 * x - 1.5374 * y - 0.4986 * z,
        -0.9692 * x + 1.8760 * y + 0.0416 * z,
        0.0556 * x - 0.2040 * y + 1.0570 * z,
    ];
    [
        encode_srgb_value(linear[0]),
        encode_srgb_value(linear[1]),
        encode_srgb_value(linear[2]),
    ]
}
/// The sRGB piecewise transfer, kept in [0, 1] for the colour-space paths
/// (`to_rgba` works in floats; image bytes round once at the blitter).
pub fn encode_srgb_value(linear: f32) -> f32 {
    let value = linear.clamp(0.0, 1.0);
    let encoded = if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    encoded.clamp(0.0, 1.0)
}

fn encode_srgb(linear: f32) -> u8 {
    let value = linear.clamp(0.0, 1.0);
    let encoded = if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    // Positive values only: truncating after +0.5 avoids `roundf` on the
    // table build and the per-pixel boundary fallback.
    (encoded.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

// ---------------------------------------------------------------------------
// Shared colour primitives for LUT-based (CMYK and Gray) ICC profiles.
// ---------------------------------------------------------------------------

/// D50 reference white used by the ICC PCS (ISO 15076-1, ICC.1).
pub(crate) const D50_WHITE: [f32; 3] = [0.9642, 1.0, 0.8249];

/// XYZ (D50) -> CIE Lab (L 0..100, a/b -128..127), the ICC v4 scale.
pub(crate) fn xyz_d50_to_lab(xyz: [f32; 3]) -> [f32; 3] {
    const DELTA3: f32 = 216.0 / 24389.0;
    const KAPPA: f32 = 24389.0 / 27.0;
    fn f(value: f32) -> f32 {
        if value > DELTA3 {
            value.cbrt()
        } else {
            (KAPPA * value + 16.0) / 116.0
        }
    }
    let fx = f(xyz[0] / D50_WHITE[0]);
    let fy = f(xyz[1] / D50_WHITE[1]);
    let fz = f(xyz[2] / D50_WHITE[2]);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIE Lab -> XYZ (D50).  Inverse of xyz_d50_to_lab.
pub(crate) fn lab_d50_to_xyz(lab: [f32; 3]) -> [f32; 3] {
    const DELTA3: f32 = 216.0 / 24389.0;
    const KAPPA: f32 = 24389.0 / 27.0;
    fn inverse(t: f32) -> f32 {
        let cube = t * t * t;
        if cube > DELTA3 {
            cube
        } else {
            (116.0 * t - 16.0) / KAPPA
        }
    }
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    [
        inverse(fx) * D50_WHITE[0],
        inverse(fy) * D50_WHITE[1],
        inverse(fz) * D50_WHITE[2],
    ]
}

/// XYZ (D50) -> encoded sRGB in [0, 1] (Bradford D50->D65, sRGB matrix and
/// transfer).
pub(crate) fn xyz_d50_to_srgb_f32(xyz: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for (channel, slot) in out.iter_mut().enumerate() {
        let linear = D50_TO_SRGB[channel][0] * xyz[0]
            + D50_TO_SRGB[channel][1] * xyz[1]
            + D50_TO_SRGB[channel][2] * xyz[2];
        *slot = encode_srgb_value(linear);
    }
    out
}

/// CIE Lab (D50) -> encoded sRGB in [0, 1].
pub(crate) fn lab_d50_to_srgb_f32(lab: [f32; 3]) -> [f32; 3] {
    xyz_d50_to_srgb_f32(lab_d50_to_xyz(lab))
}

/// Quantise encoded sRGB in [0, 1] to bytes, rounding at the midpoint.
pub(crate) fn srgb_bytes(rgb: [f32; 3]) -> [u8; 3] {
    rgb.map(|channel| (channel * 255.0).round().clamp(0.0, 255.0) as u8)
}

/// The Lab clipping lcms applies to a detected black point
/// (cmssamp.c:119-125): a lightness above 95 or below 0 means the profile is
/// synthetic and becomes 0, anything above 50 is clipped to 50, and the
/// chroma is kept.
fn clip_black_point(xyz: [f32; 3]) -> [f32; 3] {
    let lab = xyz_d50_to_lab(xyz);
    let lightness = if lab[0] > 95.0 || lab[0] < 0.0 {
        0.0
    } else {
        lab[0].min(50.0)
    };
    lab_d50_to_xyz([lightness, lab[1], lab[2]])
}

/// A one-dimensional tone curve used by LUT profiles and kTRC.
///
/// The curv/para tag types both reduce to this (ICC.1 10.6 and 10.16);
/// the LUT readers also use Table for their sampled input/output tables.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum IccCurve {
    /// Identity (curv with count 0).
    Identity,
    /// Y = X^gamma (curv with count 1).
    Gamma(f32),
    /// Sampled curve; entries are normalised to [0, 1].
    Table(Vec<f32>),
    /// ICC parametric curve, kind 0..=4; see ICC.1 10.16.
    Parametric { kind: u8, params: Vec<f32> },
}

impl IccCurve {
    /// Evaluates the curve at x (input normalised to [0, 1]).
    pub(crate) fn eval(&self, x: f32) -> f32 {
        match self {
            Self::Identity => x,
            Self::Gamma(gamma) => {
                if x < 0.0 {
                    if (*gamma - 1.0).abs() < 1.0e-6 {
                        x
                    } else {
                        0.0
                    }
                } else {
                    x.powf(*gamma)
                }
            }
            Self::Table(table) => eval_table(table, x),
            Self::Parametric { kind, params } => eval_parametric(*kind, params, x),
        }
    }

    /// Parses a curv or para element starting at offset in data.
    pub(crate) fn parse_at(data: &[u8], offset: usize) -> Option<Self> {
        match data.get(offset..offset + 4)? {
            b"curv" => {
                let count = read_u32(data, offset + 8)? as usize;
                match count {
                    0 => Some(Self::Identity),
                    1 => {
                        let fixed = u16::from_be_bytes(
                            data.get(offset + 12..offset + 14)?.try_into().ok()?,
                        );
                        let gamma = f32::from(fixed) / 256.0;
                        Some(Self::Gamma(if gamma > 0.0 { gamma } else { 1.0 }))
                    }
                    _ => {
                        if count > 0x7FFF {
                            return None;
                        }
                        let mut table = Vec::with_capacity(count);
                        for index in 0..count {
                            let at = offset + 12 + index * 2;
                            let value = u16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?);
                            table.push(f32::from(value) / 65_535.0);
                        }
                        Some(Self::Table(table))
                    }
                }
            }
            b"para" => {
                let kind = u16::from_be_bytes(data.get(offset + 8..offset + 10)?.try_into().ok()?);
                if kind > 4 {
                    return None;
                }
                let count = [1usize, 3, 4, 5, 7][kind as usize];
                let mut params = Vec::with_capacity(count);
                for index in 0..count {
                    let at = offset + 12 + index * 4;
                    params.push(read_i32(data, at)? as f32 / 65_536.0);
                }
                Some(Self::Parametric {
                    kind: kind as u8,
                    params,
                })
            }
            _ => None,
        }
    }
}

fn eval_table(table: &[f32], x: f32) -> f32 {
    if table.is_empty() {
        return x;
    }
    if table.len() == 1 {
        return table[0];
    }
    let position = x.clamp(0.0, 1.0) * (table.len() - 1) as f32;
    let index = (position as usize).min(table.len() - 2);
    let fraction = position - index as f32;
    table[index] * (1.0 - fraction) + table[index + 1] * fraction
}

fn eval_parametric(kind: u8, params: &[f32], x: f32) -> f32 {
    let get = |index: usize| params.get(index).copied().unwrap_or(0.0);
    let gamma = get(0);
    match kind {
        0 => {
            if x < 0.0 {
                if (gamma - 1.0).abs() < 1.0e-6 {
                    x
                } else {
                    0.0
                }
            } else {
                x.powf(gamma)
            }
        }
        1 => {
            let (a, b) = (get(1), get(2));
            if a.abs() < 1.0e-9 {
                return 0.0;
            }
            let disc = -b / a;
            if x >= disc {
                let base = a * x + b;
                if base > 0.0 {
                    base.powf(gamma)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        }
        2 => {
            let (a, b, c) = (get(1), get(2), get(3));
            if a.abs() < 1.0e-9 {
                return 0.0;
            }
            let disc = (-b / a).max(0.0);
            if x >= disc {
                let base = a * x + b;
                if base > 0.0 {
                    base.powf(gamma) + c
                } else {
                    0.0
                }
            } else {
                c
            }
        }
        3 => {
            let (a, b, c, d) = (get(1), get(2), get(3), get(4));
            if x >= d {
                let base = a * x + b;
                if base > 0.0 {
                    base.powf(gamma)
                } else {
                    0.0
                }
            } else {
                c * x
            }
        }
        _ => {
            let (a, b, c, d, e, f) = (get(1), get(2), get(3), get(4), get(5), get(6));
            if x >= d {
                let base = a * x + b;
                if base > 0.0 {
                    base.powf(gamma) + e
                } else {
                    e
                }
            } else {
                c * x + f
            }
        }
    }
}

/// A parsed Gray profile's kTRC transform (Gray -> Lab/sRGB).
#[derive(Clone, Debug, PartialEq)]
pub struct GrayTransform {
    curve: IccCurve,
    /// D50 XYZ black point: the kTRC at zero scaled by the D50 white, clipped
    /// the way lcms clips a detected point (cmssamp.c:64-147).  Zero for an
    /// ordinary gamma or zero-anchored table curve.
    black: [f32; 3],
}

impl GrayTransform {
    /// Parses a Gray profile and its kTRC.  Any other colour space, a
    /// missing tag or an unsupported curve returns None.
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 132 || &data[36..40] != b"acsp" || &data[16..20] != b"GRAY" {
            return None;
        }
        let tags = read_u32(data, 128)? as usize;
        for index in 0..tags {
            let entry = 132 + index * 12;
            if data.get(entry..entry + 4)? != b"kTRC" {
                continue;
            }
            let offset = read_u32(data, entry + 4)? as usize;
            let size = read_u32(data, entry + 8)? as usize;
            let end = offset.checked_add(size)?;
            data.get(offset..end)?;
            let curve = IccCurve::parse_at(data, offset)?;
            let mut transform = Self {
                curve,
                black: [0.0; 3],
            };
            transform.black = transform.detect_black_point();
            return Some(transform);
        }
        None
    }

    /// kTRC -> linear Y -> D50 XYZ (white point scaled by Y) -> sRGB, with no
    /// black point compensation ([Bpc::Off]); see [IccTransform::apply].
    pub fn apply(&self, gray: u8) -> [u8; 3] {
        srgb_bytes(xyz_d50_to_srgb_f32(self.xyz(gray)))
    }

    /// kTRC -> linear Y -> D50 XYZ -> Lab (v4 scale).
    pub fn to_pcs(&self, gray: u8) -> [f32; 3] {
        xyz_d50_to_lab(self.xyz(gray))
    }

    /// Same conversion from a 0..1 sample, without the 8-bit round trip.
    pub fn apply_f32(&self, gray: f32) -> [u8; 3] {
        srgb_bytes(xyz_d50_to_srgb_f32(self.xyz_f32(gray)))
    }

    /// 0..1 gray -> PCS Lab (v4 scale).
    pub fn to_pcs_f32(&self, gray: f32) -> [f32; 3] {
        xyz_d50_to_lab(self.xyz_f32(gray))
    }

    /// kTRC -> sRGB under a [Bpc] policy.  A Gray profile is a matrix shaper
    /// as well (`cmsIsMatrixShaper` only asks for kTRC, cmsio1.c:806-812), so
    /// the compensating layer is the same one [IccTransform] uses: the
    /// detected black point to the destination's zero, D50 fixed.
    pub fn apply_with_policy(&self, gray: u8, intent: u8, bpc: Bpc) -> [u8; 3] {
        srgb_bytes(xyz_d50_to_srgb_f32(self.xyz_with_policy(gray, intent, bpc)))
    }

    /// kTRC -> PCS Lab (v4 scale) under a [Bpc] policy.
    pub fn to_pcs_with_policy(&self, gray: u8, intent: u8, bpc: Bpc) -> [f32; 3] {
        xyz_d50_to_lab(self.xyz_with_policy(gray, intent, bpc))
    }

    /// 0..1 gray -> sRGB under a [Bpc] policy, without the 8-bit round trip.
    pub fn apply_f32_with_policy(&self, gray: f32, intent: u8, bpc: Bpc) -> [u8; 3] {
        srgb_bytes(xyz_d50_to_srgb_f32(
            self.xyz_f32_with_policy(gray, intent, bpc),
        ))
    }

    /// 0..1 gray -> PCS Lab (v4 scale) under a [Bpc] policy.
    pub fn to_pcs_f32_with_policy(&self, gray: f32, intent: u8, bpc: Bpc) -> [f32; 3] {
        xyz_d50_to_lab(self.xyz_f32_with_policy(gray, intent, bpc))
    }

    /// Lab (v4 scale) -> D50 XYZ -> Y -> inverse kTRC -> gray byte.
    pub fn from_pcs(&self, lab: [f32; 3]) -> Option<u8> {
        let y = lab_d50_to_xyz(lab)[1];
        let mut previous = self.curve.eval(0.0);
        if y <= previous {
            return Some(0);
        }
        for step in 1..=255u8 {
            let current = self.curve.eval(f32::from(step) / 255.0);
            if y <= current {
                let span = current - previous;
                let fraction = if span.abs() < 1.0e-9 {
                    0.0
                } else {
                    (y - previous) / span
                };
                let gray = (f32::from(step - 1) + fraction.clamp(0.0, 1.0)) / 255.0;
                return Some((gray * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            previous = current;
        }
        Some(255)
    }

    fn xyz(&self, gray: u8) -> [f32; 3] {
        self.xyz_f32(f32::from(gray) / 255.0)
    }

    fn xyz_f32(&self, gray: f32) -> [f32; 3] {
        let y = self.curve.eval(gray.clamp(0.0, 1.0));
        [D50_WHITE[0] * y, D50_WHITE[1] * y, D50_WHITE[2] * y]
    }

    /// lcms `BlackPointAsDarkerColorant` for a Gray shaper: kTRC at zero,
    /// scaled by the D50 white and clipped like any detected point
    /// (cmssamp.c:64-147).
    fn detect_black_point(&self) -> [f32; 3] {
        clip_black_point(self.xyz_f32(0.0))
    }

    fn xyz_with_policy(&self, gray: u8, intent: u8, bpc: Bpc) -> [f32; 3] {
        self.xyz_f32_with_policy(f32::from(gray) / 255.0, intent, bpc)
    }

    fn xyz_f32_with_policy(&self, gray: f32, intent: u8, bpc: Bpc) -> [f32; 3] {
        let xyz = self.xyz_f32(gray);
        if bpc.enabled(SRGB_TARGET_VERSION, intent) {
            compensate_black_xyz(xyz, self.black, [0.0; 3])
        } else {
            xyz
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curv_gamma(gamma: f32) -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend_from_slice(b"curv");
        tag.extend_from_slice(&[0u8; 4]);
        tag.extend_from_slice(&1u32.to_be_bytes());
        let fixed = (gamma * 256.0).round() as u16;
        tag.extend_from_slice(&fixed.to_be_bytes());
        tag
    }

    fn gray_profile(curve: &[u8]) -> Vec<u8> {
        let mut data = vec![0u8; 144];
        data[8..12].copy_from_slice(&0x0210_0000u32.to_be_bytes());
        data[12..16].copy_from_slice(b"mntr");
        data[16..20].copy_from_slice(b"GRAY");
        data[20..24].copy_from_slice(b"XYZ ");
        data[36..40].copy_from_slice(b"acsp");
        data[128..132].copy_from_slice(&1u32.to_be_bytes());
        data[132..136].copy_from_slice(b"kTRC");
        data[136..140].copy_from_slice(&144u32.to_be_bytes());
        data[140..144].copy_from_slice(&(curve.len() as u32).to_be_bytes());
        data.extend_from_slice(curve);
        data
    }

    #[test]
    fn gray_identity_curve_maps_to_linear_luminance() {
        let profile = gray_profile(&curv_gamma(1.0));
        let transform = GrayTransform::parse(&profile).expect("parse gray");
        // gray 128 -> linear Y = 128/255, neutral Lab L ~ 76.18.
        let lab = transform.to_pcs(128);
        assert!((lab[0] - 76.18).abs() < 0.5, "{lab:?}");
        assert!(lab[1].abs() < 0.05 && lab[2].abs() < 0.05, "{lab:?}");
        let rgb = transform.apply(128);
        for channel in rgb {
            assert!((i32::from(channel) - 188).abs() <= 2, "{rgb:?}");
        }
        let round_trip = transform.from_pcs(lab).expect("from_pcs");
        assert!((i32::from(round_trip) - 128).abs() <= 1, "{round_trip}");
    }

    #[test]
    fn gray_gamma_curve_endpoints() {
        let profile = gray_profile(&curv_gamma(2.2));
        let transform = GrayTransform::parse(&profile).expect("parse gray gamma");
        assert!(transform.to_pcs(0)[0].abs() < 0.01);
        assert!((transform.to_pcs(255)[0] - 100.0).abs() < 0.01);
        assert_eq!(transform.from_pcs([100.0, 0.0, 0.0]), Some(255));
        assert_eq!(transform.from_pcs([0.0, 0.0, 0.0]), Some(0));
    }

    #[test]
    fn gray_rejects_rgb_profile() {
        assert!(GrayTransform::parse(b"not a profile").is_none());
    }

    #[test]
    fn apple_gamma_profile_matches_lcms() {
        // Apple 13" RGB Standard from pdfium's `bug_42270471.pdf`.
        let colorants = [
            [0.386_871_34, 0.207_260_13, 0.012_451_172],
            [0.325_149_54, 0.680_526_73, 0.083_831_79],
            [0.252_090_45, 0.112_045_29, 0.728_546_14],
        ];
        let transform = IccTransform::with_matrix(
            [
                ToneCurve::Gamma(1.796_875),
                ToneCurve::Gamma(1.796_875),
                ToneCurve::Gamma(1.796_875),
            ],
            [
                [colorants[0][0], colorants[1][0], colorants[2][0]],
                [colorants[0][1], colorants[1][1], colorants[2][1]],
                [colorants[0][2], colorants[1][2], colorants[2][2]],
            ],
        );
        // lcms/ImageCms output for the same profile and input.
        assert_eq!(transform.apply([122, 32, 32]), [133, 47, 42]);
        assert_eq!(transform.apply([128, 64, 64]), [140, 83, 81]);
        assert_eq!(transform.apply([255, 0, 0]), [240, 37, 0]);
    }

    #[test]
    fn rgba_lut_matches_per_pixel_apply() {
        let transform = IccTransform::with_matrix(
            [
                ToneCurve::Gamma(1.796_875),
                ToneCurve::Table(vec![0.0, 0.2, 0.6, 1.0]),
                ToneCurve::Gamma(2.2),
            ],
            [
                [0.436, 0.385, 0.143],
                [0.222, 0.717, 0.061],
                [0.014, 0.097, 0.714],
            ],
        );
        let samples = [0u8, 1, 8, 16, 32, 64, 96, 128, 160, 192, 224, 255];
        let mut rgba = Vec::with_capacity(samples.len().pow(3) * 4);
        for r in samples {
            for g in samples {
                for b in samples {
                    rgba.extend_from_slice(&[r, g, b, 7]);
                }
            }
        }
        let expected: Vec<[u8; 4]> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                let mapped = transform.apply([pixel[0], pixel[1], pixel[2]]);
                [mapped[0], mapped[1], mapped[2], pixel[3]]
            })
            .collect();
        transform.apply_rgba(&mut rgba);
        let got: Vec<[u8; 4]> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
            .collect();
        for (index, (left, right)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(left, right, "pixel {index} differs");
        }
    }

    // ---------------------------------------------------------------------
    // Matrix-shaper black point compensation.
    //
    // Reference numbers come from lcms 2.19 built from the fork sources under
    // refs/engines/pdfium/third_party/lcms, driven through
    // cmsCreateTransform(profile RGB_8 -> cmsCreate_sRGBProfile() RGB_8,
    // intent, flags) with and without cmsFLAGS_BLACKPOINTCOMPENSATION, plus
    // cmsDetectBlackPoint for the points themselves.  The profiles are v4
    // display shapers with the D50 sRGB colorants and a 16-entry curv table
    // that lifts its black; an ordinary sRGB shaper has a zero black point and
    // the policy then changes nothing.
    // ---------------------------------------------------------------------

    /// The D50-adapted sRGB colorants as the ICC sRGB profile stores them
    /// (columns are rXYZ, gXYZ, bXYZ).
    const SRGB_D50: [[f32; 3]; 3] = [
        [0.436_035_16, 0.385_101_32, 0.143_066_41],
        [0.222_442_63, 0.716_934_20, 0.060_623_17],
        [0.013_900_76, 0.097_076_42, 0.713_928_22],
    ];

    fn xyz_tag(value: [f32; 3]) -> Vec<u8> {
        let mut tag = Vec::from(*b"XYZ \0\0\0\0");
        for channel in value {
            tag.extend_from_slice(&((channel * 65_536.0).round() as i32).to_be_bytes());
        }
        tag
    }

    fn curv_table(values: &[f32]) -> Vec<u8> {
        let mut tag = Vec::from(*b"curv\0\0\0\0");
        tag.extend_from_slice(&(values.len() as u32).to_be_bytes());
        for value in values {
            tag.extend_from_slice(&((value * 65_535.0).round() as u16).to_be_bytes());
        }
        tag
    }

    fn build_profile(
        version: u32,
        color_space: &[u8; 4],
        pcs: &[u8; 4],
        tags: &[(&[u8; 4], Vec<u8>)],
    ) -> Vec<u8> {
        let mut data = vec![0u8; 132];
        data[8..12].copy_from_slice(&version.to_be_bytes());
        data[12..16].copy_from_slice(b"mntr");
        data[16..20].copy_from_slice(color_space);
        data[20..24].copy_from_slice(pcs);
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
        data
    }

    /// A matrix/TRC shaper with the sRGB colorants and one curve for all three
    /// channels.
    fn shaper_profile(version: u32, trc: &[u8]) -> Vec<u8> {
        let colorant =
            |slot: usize| xyz_tag([SRGB_D50[0][slot], SRGB_D50[1][slot], SRGB_D50[2][slot]]);
        build_profile(
            version,
            b"RGB ",
            b"XYZ ",
            &[
                (b"rXYZ", colorant(0)),
                (b"gXYZ", colorant(1)),
                (b"bXYZ", colorant(2)),
                (b"wtpt", xyz_tag([0.964_202_9, 1.0, 0.824_905_4])),
                (b"rTRC", trc.to_vec()),
                (b"gTRC", trc.to_vec()),
                (b"bTRC", trc.to_vec()),
            ],
        )
    }

    /// Sixteen samples from a 5% lifted black to white: f(0) = 0.05.
    fn lifted_trc() -> Vec<u8> {
        let values: Vec<f32> = (0..16).map(|i| (i as f32 / 15.0).max(0.05)).collect();
        curv_table(&values)
    }

    /// A shaper whose black sits at L* 78 and is clipped to L* 50 by lcms'
    /// black point detector (cmssamp.c:119-125).
    fn heavy_trc() -> Vec<u8> {
        let values: Vec<f32> = (0..16).map(|i| 0.55 + 0.45 * i as f32 / 15.0).collect();
        curv_table(&values)
    }

    fn gray_profile_version(version: u32, trc: &[u8]) -> Vec<u8> {
        build_profile(
            version,
            b"GRAY",
            b"XYZ ",
            &[
                (b"wtpt", xyz_tag([0.964_202_9, 1.0, 0.824_905_4])),
                (b"kTRC", trc.to_vec()),
            ],
        )
    }

    #[test]
    fn srgb_shaper_has_a_zero_black_point() {
        let profile = shaper_profile(0x0420_0000, &curv_gamma(2.2));
        let transform = IccTransform::parse(&profile).expect("parse shaper");
        assert_eq!(transform.black, [0.0; 3]);
        // Off, On and the default policy must agree: there is nothing to
        // compensate, so the compensating layer is skipped entirely.
        for rgb in [[0, 0, 0], [64, 64, 64], [122, 32, 32], [255, 255, 255]] {
            let plain = transform.apply(rgb);
            for intent in 0..=3u8 {
                assert_eq!(transform.apply_with_policy(rgb, intent, Bpc::On), plain);
                assert_eq!(
                    transform.apply_with_policy(rgb, intent, Bpc::Default),
                    plain
                );
            }
        }
    }

    #[test]
    fn v4_shaper_bpc_matches_lcms_lifted_black() {
        let profile = shaper_profile(0x0420_0000, &lifted_trc());
        let transform = IccTransform::parse(&profile).expect("parse lifted shaper");
        // lcms cmsDetectBlackPoint: XYZ (0.04821, 0.05000, 0.04125); the Lab2
        // round trip inside the detector quantises it to about 1e-5.
        let expected_black = [0.048_213_7, 0.050_003_8, 0.041_248_1];
        for (channel, expected) in transform.black.iter().zip(expected_black) {
            assert!(
                (channel - expected).abs() < 1.0e-4,
                "{:?} vs {expected_black:?}",
                transform.black
            );
        }
        // lcms 2.19, intent 1 (relative colorimetric), BPC off, RGB_8 ->
        // sRGB RGB_8: 0 -> 3f, 64 -> 89, 128 -> bc, 255 -> ff.
        let plain = [
            (0u8, 0x3f),
            (1, 0x40),
            (8, 0x44),
            (16, 0x48),
            (32, 0x63),
            (64, 0x89),
            (128, 0xbc),
            (192, 0xe1),
            (255, 0xff),
        ];
        for (input, expected) in plain {
            let got = transform.apply_with_policy([input; 3], 1, Bpc::Off);
            assert_eq!(got, transform.apply([input; 3]));
            for channel in got {
                assert!(
                    i32::from(channel).abs_diff(i32::from(expected)) <= 1,
                    "off: {input} -> {got:?}, lcms {expected:#04x}"
                );
            }
        }
        // With the compensation the whole black is folded onto the
        // destination's zero: 0 -> 00, 64 -> 7f, 128 -> b7, 255 unchanged.
        let compensated = [
            (0u8, 0x00),
            (1, 0x03),
            (2, 0x07),
            (8, 0x16),
            (16, 0x23),
            (32, 0x50),
            (64, 0x7f),
            (128, 0xb7),
            (192, 0xdf),
            (255, 0xff),
        ];
        for (input, expected) in compensated {
            let got = transform.apply_with_policy([input; 3], 1, Bpc::On);
            for channel in got {
                assert!(
                    i32::from(channel).abs_diff(i32::from(expected)) <= 1,
                    "on: {input} -> {got:?}, lcms {expected:#04x}"
                );
            }
        }
        // Chromatic samples: the layer is diagonal in XYZ, so it shifts the
        // three channels differently.  lcms, same transform, off then on.
        let colours = [
            ([255, 0, 0], [0xff, 0x3f, 0x3f], [0xff, 0x00, 0x00]),
            ([0, 255, 0], [0x3f, 0xff, 0x3f], [0x00, 0xff, 0x00]),
            ([0, 0, 255], [0x3f, 0x3f, 0xff], [0x00, 0x00, 0xff]),
            ([20, 40, 60], [0x4f, 0x6e, 0x85], [0x30, 0x5e, 0x7a]),
            ([200, 120, 30], [0xe5, 0xb6, 0x60], [0xe4, 0xb2, 0x4b]),
            ([122, 32, 32], [0xb8, 0x63, 0x63], [0xb3, 0x50, 0x50]),
            ([128, 64, 64], [0xbc, 0x89, 0x89], [0xb7, 0x7f, 0x7f]),
        ];
        for (input, expected_off, expected_on) in colours {
            for (bpc, expected) in [(Bpc::Off, expected_off), (Bpc::On, expected_on)] {
                let got = transform.apply_with_policy(input, 1, bpc);
                for (index, channel) in got.iter().enumerate() {
                    assert!(
                        i32::from(*channel).abs_diff(i32::from(expected[index])) <= 1,
                        "{input:?} {bpc:?} -> {got:?}, lcms {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn v4_shaper_default_policy_follows_the_intent() {
        let profile = shaper_profile(0x0420_0000, &lifted_trc());
        let transform = IccTransform::parse(&profile).expect("parse lifted shaper");
        let rgb = [32, 32, 32];
        // cmscnvrt.c:1119-1135 forces BPC for a v4 profile under intent 0/2,
        // so the default policy equals the explicit On there.
        for intent in [0u8, 2] {
            assert_eq!(
                transform.apply_with_policy(rgb, intent, Bpc::Default),
                transform.apply_with_policy(rgb, intent, Bpc::On),
            );
        }
        // Relative colorimetric keeps the detected black unless the caller
        // asks for the compensation.
        assert_eq!(
            transform.apply_with_policy(rgb, 1, Bpc::Default),
            transform.apply_with_policy(rgb, 1, Bpc::Off),
        );
        // Absolute colorimetric never compensates, even when forced
        // (cmscnvrt.c:1123-1124).
        for bpc in [Bpc::Default, Bpc::On] {
            assert_eq!(
                transform.apply_with_policy(rgb, 3, bpc),
                transform.apply_with_policy(rgb, 3, Bpc::Off),
            );
        }
    }

    #[test]
    fn v2_shaper_default_policy_uses_the_srgb_target() {
        // lcms keys the forced flag on the destination profile's version, not
        // the source's (ComputeConversion(i) reads BPC[i], cmscnvrt.c:610-618).
        // pdfium's destination is always v4 sRGB, so a v2 source is
        // compensated under intent 0/2 even without the flag; relative
        // colorimetric is not forced.  Real v2 shapers have a zero black
        // point, so the difference is only observable on a profile that lifts
        // its black like this one.
        let profile = shaper_profile(0x0210_0000, &lifted_trc());
        let transform = IccTransform::parse(&profile).expect("parse v2 shaper");
        let rgb = [32, 32, 32];
        for intent in [0u8, 2] {
            assert_eq!(
                transform.apply_with_policy(rgb, intent, Bpc::Default),
                transform.apply_with_policy(rgb, intent, Bpc::On),
                "intent {intent} default is the forced BPC"
            );
            assert_ne!(
                transform.apply_with_policy(rgb, intent, Bpc::Default),
                transform.apply_with_policy(rgb, intent, Bpc::Off),
                "intent {intent} compensation changes the output"
            );
        }
        assert_eq!(
            transform.apply_with_policy(rgb, 1, Bpc::Default),
            transform.apply_with_policy(rgb, 1, Bpc::Off),
        );
    }

    #[test]
    fn shaper_black_point_is_clipped_to_l50() {
        let profile = shaper_profile(0x0420_0000, &heavy_trc());
        let transform = IccTransform::parse(&profile).expect("parse heavy shaper");
        // Device black is L* 78, so lcms keeps the clipped L* 50 point:
        // XYZ (0.17759, 0.18419, 0.15194).
        let expected_black = [0.177_593, 0.184_187, 0.151_937];
        for (channel, expected) in transform.black.iter().zip(expected_black) {
            assert!(
                (channel - expected).abs() < 1.0e-4,
                "{:?} vs {expected_black:?}",
                transform.black
            );
        }
        // lcms intent 1: 0 -> c4 uncompensated, b3 compensated.
        assert_eq!(transform.apply_with_policy([0; 3], 1, Bpc::Off), [0xc4; 3]);
        assert_eq!(transform.apply_with_policy([0; 3], 1, Bpc::On), [0xb3; 3]);
        assert_eq!(transform.apply_with_policy([64; 3], 1, Bpc::Off), [0xd5; 3]);
        assert_eq!(transform.apply_with_policy([64; 3], 1, Bpc::On), [0xc9; 3]);
    }

    #[test]
    fn gray_ktrc_bpc_matches_lcms() {
        let profile = gray_profile_version(0x0420_0000, &lifted_trc());
        let transform = GrayTransform::parse(&profile).expect("parse gray lifted");
        // A Gray shaper's black point is the kTRC at zero scaled by D50, so
        // it matches the RGB shaper with the same curve.
        let expected_black = [0.048_213_7, 0.050_003_8, 0.041_248_1];
        for (channel, expected) in transform.black.iter().zip(expected_black) {
            assert!(
                (channel - expected).abs() < 1.0e-4,
                "{:?} vs {expected_black:?}",
                transform.black
            );
        }
        // lcms intent 1, Gray_8 -> sRGB RGB_8: 0 -> 3f, 64 -> 89, 128 -> bc;
        // with BPC 0 -> 00, 64 -> 7f, 128 -> b7.
        for (input, plain, compensated) in [
            (0u8, 0x3f, 0x00),
            (1, 0x40, 0x03),
            (8, 0x44, 0x16),
            (64, 0x89, 0x7f),
            (128, 0xbc, 0xb7),
            (192, 0xe1, 0xdf),
            (255, 0xff, 0xff),
        ] {
            let off = transform.apply_with_policy(input, 1, Bpc::Off);
            let on = transform.apply_with_policy(input, 1, Bpc::On);
            for channel in off {
                assert!(
                    i32::from(channel).abs_diff(i32::from(plain)) <= 1,
                    "gray {input} off -> {off:?}, lcms {plain:#04x}"
                );
            }
            for channel in on {
                assert!(
                    i32::from(channel).abs_diff(i32::from(compensated)) <= 1,
                    "gray {input} on -> {on:?}, lcms {compensated:#04x}"
                );
            }
        }
        // The default policy is the same version rule as for a shaper, and
        // apply() still means no compensation.
        assert_eq!(
            transform.apply(0),
            transform.apply_with_policy(0, 0, Bpc::Off)
        );
        assert_eq!(
            transform.apply_with_policy(0, 0, Bpc::Default),
            transform.apply_with_policy(0, 0, Bpc::On),
        );
        assert_eq!(
            transform.apply_with_policy(0, 1, Bpc::Default),
            transform.apply_with_policy(0, 1, Bpc::Off),
        );
    }

    #[test]
    fn rgba_policy_matches_per_pixel_apply() {
        let profile = shaper_profile(0x0420_0000, &lifted_trc());
        let transform = IccTransform::parse(&profile).expect("parse lifted shaper");
        let samples = [0u8, 1, 8, 32, 64, 128, 192, 255];
        for bpc in [Bpc::Off, Bpc::On, Bpc::Default] {
            let mut rgba = Vec::new();
            for r in samples {
                for g in samples {
                    rgba.extend_from_slice(&[r, g, 128, 9]);
                }
            }
            let expected: Vec<[u8; 4]> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| {
                    let rgb = transform.apply_with_policy([pixel[0], pixel[1], pixel[2]], 0, bpc);
                    [rgb[0], rgb[1], rgb[2], pixel[3]]
                })
                .collect();
            transform.apply_rgba_with_policy(&mut rgba, 0, bpc);
            for (index, (pixel, want)) in rgba.as_chunks::<4>().0.iter().zip(&expected).enumerate()
            {
                assert_eq!(pixel, want, "pixel {index}, policy {bpc:?}");
            }
        }
    }
}
