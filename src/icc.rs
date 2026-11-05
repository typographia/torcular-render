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

fn encode_srgb(linear: f32) -> u8 {
    let value = linear.clamp(0.0, 1.0);
    let encoded = if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    (encoded.clamp(0.0, 1.0) * 255.0).round() as u8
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
}
