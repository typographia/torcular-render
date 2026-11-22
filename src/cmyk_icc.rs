//! Four-channel ICC transforms (CMYK device profiles).
//!
//! The render crate icc module covers matrix/TRC RGB profiles.  A CMYK
//! profile instead uses an A2B0 LUT: input tables -> a 4-D CLUT -> a matrix
//! -> output tables, producing PCS Lab or XYZ.  This module implements the
//! lut16Type (mft2) element in both its v2 and v4 layouts; both Ghostscript
//! profiles under /usr/share/ghostscript use it.

/// A parsed CMYK -> PCS transform (A2B0 / mft2).
#[derive(Clone, Debug, PartialEq)]
pub struct CmykIccTransform {
    grid: usize,
    /// n entries per input channel, indexed [entry][channel].
    input: Vec<[u16; 4]>,
    /// grid^4 * 3, channel-last.
    clut: Vec<u16>,
    /// m entries per output channel.
    output: [Vec<u16>; 3],
    matrix: [f32; 9],
    pcs_lab: bool,
}

impl CmykIccTransform {
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 132 || &data[16..20] != b"CMYK".as_slice() {
            return None;
        }
        let pcs_lab = match &data[20..24] {
            b"Lab " => true,
            b"XYZ " => false,
            _ => return None,
        };
        let tags = u32::from_be_bytes(data[128..132].try_into().ok()?) as usize;
        let mut a2b0 = None;
        for index in 0..tags {
            let offset = 132 + index * 12;
            let entry = data.get(offset..offset + 12)?;
            if &entry[..4] == b"A2B0".as_slice() {
                let at = u32::from_be_bytes(entry[4..8].try_into().ok()?) as usize;
                let size = u32::from_be_bytes(entry[8..12].try_into().ok()?) as usize;
                a2b0 = Some((at, size));
                break;
            }
        }
        let (at, size) = a2b0?;
        let tag = data.get(at..at.checked_add(size)?)?;
        if &tag[..4] != b"mft2".as_slice() || tag[8] != 4 || tag[9] != 3 {
            return None;
        }
        // ICC v4 moved the grid to a u16 and inserted four reserved bytes;
        // v2 stores a u8 grid + one reserved byte and starts the matrix at 12.
        let version = data[8];
        let (grid, matrix_at, n_at) = if version >= 4 {
            (
                u16::from_be_bytes(tag[10..12].try_into().ok()?) as usize,
                16,
                52,
            )
        } else {
            (usize::from(tag[10]), 12, 48)
        };
        let n = u16::from_be_bytes(tag[n_at..n_at + 2].try_into().ok()?) as usize;
        let m = u16::from_be_bytes(tag[n_at + 2..n_at + 4].try_into().ok()?) as usize;
        if !(2..=255).contains(&grid) || n < 2 || m < 2 {
            return None;
        }
        let mut matrix = [0.0f32; 9];
        for (index, slot) in matrix.iter_mut().enumerate() {
            let at = matrix_at + index * 4;
            *slot = i32::from_be_bytes(tag[at..at + 4].try_into().ok()?) as f32 / 65536.0;
        }
        let mut cursor = n_at + 4;
        // Input tables are channel-major: n entries for channel 0, then 1..
        let mut input = vec![[0u16; 4]; n];
        for channel in 0..4 {
            for entry in input.iter_mut() {
                entry[channel] = u16::from_be_bytes(tag[cursor..cursor + 2].try_into().ok()?);
                cursor += 2;
            }
        }
        let clut_len = grid.checked_pow(4)?.checked_mul(3)?;
        let mut clut = Vec::with_capacity(clut_len);
        for _ in 0..clut_len {
            clut.push(u16::from_be_bytes(tag[cursor..cursor + 2].try_into().ok()?));
            cursor += 2;
        }
        let mut output = [Vec::new(), Vec::new(), Vec::new()];
        for channel in &mut output {
            for _ in 0..m {
                channel.push(u16::from_be_bytes(tag[cursor..cursor + 2].try_into().ok()?));
                cursor += 2;
            }
        }
        Some(Self {
            grid,
            input,
            clut,
            output,
            matrix,
            pcs_lab,
        })
    }

    pub fn apply(&self, cmyk: [u8; 4]) -> [u8; 3] {
        let grid = self.grid;
        let last = grid - 1;
        let mut base = [0usize; 4];
        let mut frac = [0.0f32; 4];
        for channel in 0..4 {
            let x = f32::from(cmyk[channel]) / 255.0 * (self.input.len() - 1) as f32;
            let i0 = x.floor() as usize;
            let i1 = (i0 + 1).min(self.input.len() - 1);
            let t = x - i0 as f32;
            let value = (f32::from(self.input[i0][channel]) * (1.0 - t)
                + f32::from(self.input[i1][channel]) * t)
                / 65535.0;
            let scaled = value.clamp(0.0, 1.0) * last as f32;
            base[channel] = (scaled.floor() as usize).min(last);
            frac[channel] = scaled - base[channel] as f32;
        }
        // 4-D multilinear interpolation over the 16 CLUT corners.
        let mut pcs = [0.0f32; 3];
        for corner in 0..16usize {
            let mut weight = 1.0f32;
            let mut index = 0usize;
            for channel in 0..4 {
                let high = (corner >> channel) & 1;
                let coordinate = (base[channel] + high).min(last);
                weight *= if high == 1 {
                    frac[channel]
                } else {
                    1.0 - frac[channel]
                };
                index = index * grid + coordinate;
            }
            if weight == 0.0 {
                continue;
            }
            index *= 3;
            for channel in 0..3 {
                pcs[channel] += weight * f32::from(self.clut[index + channel]) / 65535.0;
            }
        }
        let mut mixed = [0.0f32; 3];
        for row in 0..3 {
            for column in 0..3 {
                mixed[row] += self.matrix[row * 3 + column] * pcs[column];
            }
        }
        let mut out = [0.0f32; 3];
        for channel in 0..3 {
            let table = &self.output[channel];
            let x = mixed[channel].clamp(0.0, 1.0) * (table.len() - 1) as f32;
            let i0 = x.floor() as usize;
            let i1 = (i0 + 1).min(table.len() - 1);
            let t = x - i0 as f32;
            out[channel] = (f32::from(table[i0]) * (1.0 - t) + f32::from(table[i1]) * t)
                / 65535.0;
        }
        let rgb = if self.pcs_lab {
            // ICC Lab PCS: L* 100 and a*/b* 255 span 65280, not 65535.
            let scale = 65535.0 / 65280.0;
            lab_d50_to_srgb(
                out[0] * 100.0 * scale,
                out[1] * 255.0 * scale - 128.0,
                out[2] * 255.0 * scale - 128.0,
            )
        } else {
            let xyz = [out[0] * 1.999, out[1] * 1.999, out[2] * 1.999];
            let (l, a, b) = xyz_d50_to_lab(xyz);
            lab_d50_to_srgb(l, a, b)
        };
        [
            (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8,
            (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8,
            (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8,
        ]
    }
}

fn lab_d50_to_srgb(lightness: f32, astar: f32, bstar: f32) -> [f32; 3] {
    let fy = (lightness + 16.0) / 116.0;
    let fx = fy + astar / 500.0;
    let fz = fy - bstar / 200.0;
    fn inverse(t: f32) -> f32 {
        let cube = t * t * t;
        if cube > 0.008856 {
            cube
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    }
    let x = inverse(fx) * 0.96422;
    let y = inverse(fy);
    let z = inverse(fz) * 0.82521;
    // Bradford D50 -> D65, then the sRGB matrix and transfer.
    let xd = 0.9555766 * x - 0.0230393 * y + 0.0631636 * z;
    let yd = -0.0282895 * x + 1.0099416 * y + 0.0210077 * z;
    let zd = 0.0122982 * x - 0.0204830 * y + 1.3299098 * z;
    let linear = [
        3.2404542 * xd - 1.5371385 * yd - 0.4985314 * zd,
        -0.9692660 * xd + 1.8760108 * yd + 0.0415560 * zd,
        0.0556434 * xd - 0.2040259 * yd + 1.0572252 * zd,
    ];
    [
        crate::icc::encode_srgb_value(linear[0]),
        crate::icc::encode_srgb_value(linear[1]),
        crate::icc::encode_srgb_value(linear[2]),
    ]
}

fn xyz_d50_to_lab(xyz: [f32; 3]) -> (f32, f32, f32) {
    const WHITE: [f32; 3] = [0.9642, 1.0, 0.8249];
    fn f(value: f32) -> f32 {
        if value > 0.008856 {
            value.cbrt()
        } else {
            7.787 * value + 16.0 / 116.0
        }
    }
    let fx = f(xyz[0] / WHITE[0]);
    let fy = f(xyz[1] / WHITE[1]);
    let fz = f(xyz[2] / WHITE[2]);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_cmyk_profile_matches_lcms() {
        let Ok(data) = std::fs::read(
            "/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc",
        ) else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        let cases = [
            ([0, 0, 0, 0], [255, 255, 255]),
            ([255, 0, 0, 0], [0, 176, 240]),
            ([0, 255, 0, 0], [237, 39, 144]),
            ([0, 0, 255, 0], [255, 242, 21]),
            ([0, 0, 0, 255], [55, 53, 53]),
            ([128, 64, 32, 16], [127, 160, 187]),
        ];
        for (cmyk, expected) in cases {
            let got = transform.apply(cmyk);
            for channel in 0..3 {
                let delta = i32::from(got[channel]) - i32::from(expected[channel]);
                assert!(
                    delta.abs() <= 6,
                    "{cmyk:?} -> {got:?}, lcms {expected:?}"
                );
            }
        }
    }
}
