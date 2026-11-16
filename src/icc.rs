//! Matrix/TRC ICC profile support.
//!
//! PDF `/ICCBased` colour spaces often carry a small matrix-shaper profile:
//! XYZ colorants plus per-channel tone curves.  This is the same model lcms
//! uses for those profiles, so applying it here reproduces pdfium's colour
//! management without linking a C library.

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
        let input = f32::from(value) / 255.0;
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
        Some(Self {
            curves: curves.map(Option::unwrap),
            matrix,
        })
    }

    pub fn apply(&self, rgb: [u8; 3]) -> [u8; 3] {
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
        let mut out = [0u8; 3];
        for (channel, value) in out.iter_mut().enumerate() {
            let linear_srgb = D50_TO_SRGB[channel][0] * xyz[0]
                + D50_TO_SRGB[channel][1] * xyz[1]
                + D50_TO_SRGB[channel][2] * xyz[2];
            *value = encode_srgb(linear_srgb);
        }
        out
    }

    /// Applies the transform to a whole RGBA buffer.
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
                values[index][0] =
                    combined[0][0] * r + combined[0][1] * g + combined[0][2] * b;
                values[index][1] =
                    combined[1][0] * r + combined[1][1] * g + combined[1][2] * b;
                values[index][2] =
                    combined[2][0] * r + combined[2][1] * g + combined[2][2] * b;
            }
            for (index, pixel) in pixels.iter_mut().enumerate() {
                for channel in 0..3 {
                    pixel[channel] = encode_exact(values[index][channel]);
                }
            }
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
const SRGB_PRIMARIES_XYZ: [[f32; 3]; 3] = [
    [0.64, 0.30, 0.15],
    [0.33, 0.60, 0.06],
    [0.03, 0.10, 0.79],
];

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_gamma_profile_matches_lcms() {
        // Apple 13" RGB Standard from pdfium's `bug_42270471.pdf`.
        let colorants = [
            [0.386_871_34, 0.207_260_13, 0.012_451_172],
            [0.325_149_54, 0.680_526_73, 0.083_831_79],
            [0.252_090_45, 0.112_045_29, 0.728_546_14],
        ];
        let transform = IccTransform {
            curves: [
                ToneCurve::Gamma(1.796_875),
                ToneCurve::Gamma(1.796_875),
                ToneCurve::Gamma(1.796_875),
            ],
            matrix: [
                [colorants[0][0], colorants[1][0], colorants[2][0]],
                [colorants[0][1], colorants[1][1], colorants[2][1]],
                [colorants[0][2], colorants[1][2], colorants[2][2]],
            ],
        };
        // lcms/ImageCms output for the same profile and input.
        assert_eq!(transform.apply([122, 32, 32]), [133, 47, 42]);
        assert_eq!(transform.apply([128, 64, 64]), [140, 83, 81]);
        assert_eq!(transform.apply([255, 0, 0]), [240, 37, 0]);
    }

    #[test]
    fn rgba_lut_matches_per_pixel_apply() {
        let transform = IccTransform {
            curves: [
                ToneCurve::Gamma(1.796_875),
                ToneCurve::Table(vec![0.0, 0.2, 0.6, 1.0]),
                ToneCurve::Gamma(2.2),
            ],
            matrix: [
                [0.436, 0.385, 0.143],
                [0.222, 0.717, 0.061],
                [0.014, 0.097, 0.714],
            ],
        };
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
}
