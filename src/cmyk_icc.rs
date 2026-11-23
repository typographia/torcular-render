//! Four-channel ICC transforms (CMYK device profiles).
//!
//! A CMYK profile maps device channels to the PCS with an A2B tag and back
//! with a B2A tag.  Four tag types carry that mapping: lut8Type (mft1),
//! lut16Type (mft2), lutAtoBType (mAB) and lutBtoAType (mBA).  This module
//! parses all four and evaluates the ICC pipeline
//!
//!   mft1/mft2: input tables -> CLUT -> (matrix, XYZ only) -> output tables
//!   mAB:       A curves -> CLUT -> M curves -> (matrix, XYZ only) -> B curves
//!   mBA:       B curves -> (matrix, XYZ only) -> M curves -> CLUT -> A curves
//!
//! then decodes the PCS using the fixed-point rules in lcms cmspcs.c.  The
//! matrix is only honoured for an XYZ PCS, as the ICC specification defines
//! it for XYZ only (ICC.1 10.10/10.11).

use crate::icc::IccCurve;

/// A parsed CMYK profile: A2B tables (device -> PCS) and B2A tables
/// (PCS -> device), indexed by intent 0/1/2.
#[derive(Clone, Debug, PartialEq)]
pub struct CmykIccTransform {
    a2b: [Option<Lut>; 3],
    b2a: [Option<Lut>; 3],
}

impl CmykIccTransform {
    /// Parses a CMYK profile.  A non-CMYK colour space, a PCS other than
    /// Lab/XYZ, or a profile with no A2B table returns None.
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 132 || &data[16..20] != b"CMYK" {
            return None;
        }
        let pcs_lab = match data.get(20..24)? {
            b"Lab " => true,
            b"XYZ " => false,
            _ => return None,
        };
        let tags = read_u32(data, 128)? as usize;
        if 132usize.checked_add(tags.checked_mul(12)?)? > data.len() {
            return None;
        }
        let mut a2b: [Option<Lut>; 3] = [None, None, None];
        let mut b2a: [Option<Lut>; 3] = [None, None, None];
        for index in 0..tags {
            let entry = 132 + index * 12;
            let signature = data.get(entry..entry + 4)?;
            let offset = read_u32(data, entry + 4)? as usize;
            let size = read_u32(data, entry + 8)? as usize;
            let end = offset.checked_add(size)?;
            let tag = data.get(offset..end)?;
            let (forward, intent) = match signature {
                b"A2B0" => (true, 0usize),
                b"A2B1" => (true, 1),
                b"A2B2" => (true, 2),
                b"B2A0" => (false, 0),
                b"B2A1" => (false, 1),
                b"B2A2" => (false, 2),
                _ => continue,
            };
            if let Some(lut) = parse_lut(tag, pcs_lab) {
                if forward {
                    a2b[intent] = Some(lut);
                } else {
                    b2a[intent] = Some(lut);
                }
            }
        }
        if a2b.iter().all(Option::is_none) && b2a.iter().all(Option::is_none) {
            return None;
        }
        Some(Self { a2b, b2a })
    }

    /// Device CMYK -> sRGB using intent 0 (perceptual).
    pub fn apply(&self, cmyk: [u8; 4]) -> [u8; 3] {
        self.apply_with_intent(cmyk, 0)
    }

    /// Device CMYK -> sRGB using the selected rendering intent.
    pub fn apply_with_intent(&self, cmyk: [u8; 4], intent: u8) -> [u8; 3] {
        match self.to_pcs(cmyk, intent) {
            Some(lab) => crate::icc::srgb_bytes(crate::icc::lab_d50_to_srgb_f32(lab)),
            // No forward (A2B) table: fall back to the device formula rather
            // than painting the image black.
            None => crate::cmyk::to_rgb(cmyk[0], cmyk[1], cmyk[2], cmyk[3]),
        }
    }

    /// Device CMYK -> PCS Lab (L 0..100, a/b -128..127).
    pub fn to_pcs(&self, cmyk: [u8; 4], intent: u8) -> Option<[f32; 3]> {
        let lut = pick(&self.a2b, intent)?;
        let input = [
            f32::from(cmyk[0]) / 255.0,
            f32::from(cmyk[1]) / 255.0,
            f32::from(cmyk[2]) / 255.0,
            f32::from(cmyk[3]) / 255.0,
        ];
        let output = lut.eval(&input);
        lut.decode_pcs(&output)
    }

    /// PCS Lab -> device CMYK.  None when the profile has no B2A table.
    pub fn from_pcs(&self, lab: [f32; 3], intent: u8) -> Option<[u8; 4]> {
        let lut = pick(&self.b2a, intent)?;
        let input = lut.encode_pcs(lab);
        let output = lut.eval(&input);
        if output.len() < 4 {
            return None;
        }
        Some([
            quantize(output[0]),
            quantize(output[1]),
            quantize(output[2]),
            quantize(output[3]),
        ])
    }

    /// Links source device CMYK through the PCS into a destination device
    /// CMYK: source A2B -> PCS -> destination B2A.
    pub fn link(source: &Self, dest: &Self, cmyk: [u8; 4], intent: u8) -> Option<[u8; 4]> {
        let lab = source.to_pcs(cmyk, intent)?;
        dest.from_pcs(lab, intent)
    }

    /// Whether the profile has any usable B2A table (PCS -> device), i.e.
    /// whether [from_pcs](Self::from_pcs) and [link](Self::link) can run.
    pub fn has_reverse(&self) -> bool {
        self.b2a.iter().any(Option::is_some)
    }
}

impl CmykIccTransform {
    /// Device CMYK (0..1 floats) -> PCS Lab without quantising to bytes.
    pub fn to_pcs_f32(&self, input: &[f32], intent: u8) -> Option<[f32; 3]> {
        let lut = pick(&self.a2b, intent)?;
        lut.decode_pcs(&lut.eval(input))
    }

    /// Device CMYK (0..1 floats) -> sRGB.  Falls back to the device formula
    /// when the profile has no forward table.
    pub fn apply_f32(&self, input: &[f32], intent: u8) -> [u8; 3] {
        match self.to_pcs_f32(input, intent) {
            Some(lab) => crate::icc::srgb_bytes(crate::icc::lab_d50_to_srgb_f32(lab)),
            None => {
                let sample = |index: usize| {
                    (input.get(index).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u8
                };
                crate::cmyk::to_rgb(sample(0), sample(1), sample(2), sample(3))
            }
        }
    }
}

/// A three-channel LUT profile (an `RGB ` device space with A2B/B2A tags).
///
/// Matrix/TRC RGB profiles stay on `icc::IccTransform`; this covers the
/// v4 display/print profiles that describe their conversion as a LUT.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbLutTransform {
    a2b: [Option<Lut>; 3],
    b2a: [Option<Lut>; 3],
}

impl RgbLutTransform {
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 132 || &data[16..20] != b"RGB " {
            return None;
        }
        let pcs_lab = match data.get(20..24)? {
            b"Lab " => true,
            b"XYZ " => false,
            _ => return None,
        };
        let tags = read_u32(data, 128)? as usize;
        if 132usize.checked_add(tags.checked_mul(12)?)? > data.len() {
            return None;
        }
        let mut a2b: [Option<Lut>; 3] = [None, None, None];
        let mut b2a: [Option<Lut>; 3] = [None, None, None];
        for index in 0..tags {
            let entry = 132 + index * 12;
            let signature = data.get(entry..entry + 4)?;
            let offset = read_u32(data, entry + 4)? as usize;
            let size = read_u32(data, entry + 8)? as usize;
            let end = offset.checked_add(size)?;
            let tag = data.get(offset..end)?;
            let (forward, intent) = match signature {
                b"A2B0" => (true, 0usize),
                b"A2B1" => (true, 1),
                b"A2B2" => (true, 2),
                b"B2A0" => (false, 0),
                b"B2A1" => (false, 1),
                b"B2A2" => (false, 2),
                _ => continue,
            };
            if let Some(lut) = parse_lut(tag, pcs_lab) {
                if forward {
                    a2b[intent] = Some(lut);
                } else {
                    b2a[intent] = Some(lut);
                }
            }
        }
        if a2b.iter().all(Option::is_none) && b2a.iter().all(Option::is_none) {
            return None;
        }
        Some(Self { a2b, b2a })
    }

    pub fn has_forward(&self) -> bool {
        self.a2b.iter().any(Option::is_some)
    }

    pub fn has_reverse(&self) -> bool {
        self.b2a.iter().any(Option::is_some)
    }

    /// Device RGB -> sRGB using intent 0 (perceptual).
    pub fn apply(&self, rgb: [u8; 3]) -> [u8; 3] {
        self.apply_with_intent(rgb, 0)
    }

    pub fn apply_with_intent(&self, rgb: [u8; 3], intent: u8) -> [u8; 3] {
        match self.to_pcs(rgb, intent) {
            Some(lab) => crate::icc::srgb_bytes(crate::icc::lab_d50_to_srgb_f32(lab)),
            // No forward table: the device RGB values are already sRGB.
            None => rgb,
        }
    }

    pub fn apply_f32(&self, input: &[f32], intent: u8) -> [u8; 3] {
        match self.to_pcs_f32(input, intent) {
            Some(lab) => crate::icc::srgb_bytes(crate::icc::lab_d50_to_srgb_f32(lab)),
            None => {
                let sample = |index: usize| {
                    (input.get(index).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u8
                };
                [sample(0), sample(1), sample(2)]
            }
        }
    }

    pub fn to_pcs(&self, rgb: [u8; 3], intent: u8) -> Option<[f32; 3]> {
        self.to_pcs_f32(
            &[
                f32::from(rgb[0]) / 255.0,
                f32::from(rgb[1]) / 255.0,
                f32::from(rgb[2]) / 255.0,
            ],
            intent,
        )
    }

    /// Device RGB (0..1 floats) -> PCS Lab without quantising to bytes.
    pub fn to_pcs_f32(&self, input: &[f32], intent: u8) -> Option<[f32; 3]> {
        let lut = pick(&self.a2b, intent)?;
        lut.decode_pcs(&lut.eval(input))
    }

    /// PCS Lab -> device RGB.  None when the profile has no B2A table.
    pub fn from_pcs(&self, lab: [f32; 3], intent: u8) -> Option<[u8; 3]> {
        let lut = pick(&self.b2a, intent)?;
        let output = lut.eval(&lut.encode_pcs(lab));
        if output.len() < 3 {
            return None;
        }
        Some([
            quantize(output[0]),
            quantize(output[1]),
            quantize(output[2]),
        ])
    }
}

fn quantize(value: f32) -> u8 {
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Selects the LUT for an intent.  Intent 3 (absolute) uses the relative
/// table because no white-point adaptation is implemented; a missing intent
/// falls back to intent 0, then to any available table (lcms cmsio1.c).
fn pick(tables: &[Option<Lut>; 3], intent: u8) -> Option<&Lut> {
    let index = match intent {
        1 => 1,
        2 => 2,
        3 => 1,
        _ => 0,
    };
    tables[index]
        .as_ref()
        .or_else(|| tables[0].as_ref())
        .or_else(|| tables.iter().flatten().next())
}

/// One parsed LUT, as an ordered list of stages followed by a PCS encoding.
#[derive(Clone, Debug, PartialEq)]
struct Lut {
    input_channels: usize,
    output_channels: usize,
    stages: Vec<Stage>,
    /// Normalised code 1.0 equals this value: 65280 (0xFF00) for lut8 Lab/PCS
    /// so that an 8-bit value expands as v << 8, 65535 otherwise.
    code_scale: f32,
    /// True for mAB/mBA, whose Lab PCS uses the v4 encoding.
    lab_v4: bool,
    pcs_lab: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum Stage {
    Curves(Vec<IccCurve>),
    Clut(Clut),
    Matrix(Matrix),
}

#[derive(Clone, Debug, PartialEq)]
struct Clut {
    /// Grid points per input channel.
    grid: Vec<usize>,
    output_channels: usize,
    /// Entries normalised to 0..=65535, output channel last.
    data: Vec<u16>,
}

#[derive(Clone, Debug, PartialEq)]
struct Matrix {
    m: [[f32; 3]; 3],
    off: [f32; 3],
}

impl Lut {
    /// Runs the stage sequence on a normalised input vector.
    fn eval(&self, input: &[f32]) -> Vec<f32> {
        let mut value = input.to_vec();
        for stage in &self.stages {
            match stage {
                Stage::Curves(curves) => {
                    for (channel, curve) in curves.iter().enumerate() {
                        if let Some(slot) = value.get_mut(channel) {
                            *slot = curve.eval(*slot).clamp(0.0, 1.0);
                        }
                    }
                }
                Stage::Clut(clut) => value = clut.eval(&value),
                Stage::Matrix(matrix) => {
                    let xyz = [
                        value.first().copied().unwrap_or(0.0),
                        value.get(1).copied().unwrap_or(0.0),
                        value.get(2).copied().unwrap_or(0.0),
                    ];
                    value = matrix.apply(xyz).to_vec();
                }
            }
        }
        value
    }

    /// Normalised pipeline output -> PCS Lab.
    fn decode_pcs(&self, output: &[f32]) -> Option<[f32; 3]> {
        let code = |channel: usize| output.get(channel).copied().unwrap_or(0.0) * self.code_scale;
        if self.pcs_lab {
            let (lightness, astar, bstar) = if self.lab_v4 {
                (
                    code(0) / 655.35,
                    code(1) / 257.0 - 128.0,
                    code(2) / 257.0 - 128.0,
                )
            } else {
                (
                    code(0) / 652.8,
                    code(1) / 256.0 - 128.0,
                    code(2) / 256.0 - 128.0,
                )
            };
            Some([lightness, astar, bstar])
        } else {
            // XYZ PCS: 0..=65535 spans 0..=MAX_ENCODEABLE_XYZ (1 + 32767/32768),
            // i.e. v / 32768 (lcms cmspcs.c XYZ2float).
            let xyz = [code(0) / 32768.0, code(1) / 32768.0, code(2) / 32768.0];
            Some(crate::icc::xyz_d50_to_lab(xyz))
        }
    }

    /// PCS Lab -> normalised pipeline input.
    fn encode_pcs(&self, lab: [f32; 3]) -> Vec<f32> {
        let code = if self.pcs_lab {
            if self.lab_v4 {
                [
                    lab[0] * 655.35,
                    (lab[1] + 128.0) * 257.0,
                    (lab[2] + 128.0) * 257.0,
                ]
            } else {
                [
                    lab[0] * 652.8,
                    (lab[1] + 128.0) * 256.0,
                    (lab[2] + 128.0) * 256.0,
                ]
            }
        } else {
            let xyz = crate::icc::lab_d50_to_xyz(lab);
            [xyz[0] * 32768.0, xyz[1] * 32768.0, xyz[2] * 32768.0]
        };
        code.iter()
            .map(|value| value.clamp(0.0, 65535.0) / self.code_scale)
            .collect()
    }
}

impl Clut {
    fn eval(&self, input: &[f32]) -> Vec<f32> {
        let channels = self.grid.len();
        // First input channel is the most significant, output channel last.
        let mut strides = vec![0usize; channels];
        if channels > 0 {
            strides[channels - 1] = self.output_channels;
            for channel in (0..channels - 1).rev() {
                strides[channel] = strides[channel + 1] * self.grid[channel + 1];
            }
        }
        // lcms uses tetrahedral interpolation for three inputs and a linear
        // blend of two tetrahedral slices for four inputs
        // (cmsintrp.c TetrahedralInterpFloat / Eval4InputsFloat).
        match channels {
            3 => self.eval_tetra3(input, &self.grid, &strides, 0),
            4 => {
                let last = (self.grid[0] - 1) as f32;
                let position = input[0].clamp(0.0, 1.0) * last;
                let low = (position.floor() as usize).min(self.grid[0] - 1);
                let rest = position - low as f32;
                let high = if position >= last { low } else { low + 1 };
                let first = self.eval_tetra3(
                    &input[1..],
                    &self.grid[1..],
                    &strides[1..],
                    low * strides[0],
                );
                let second = self.eval_tetra3(
                    &input[1..],
                    &self.grid[1..],
                    &strides[1..],
                    high * strides[0],
                );
                first
                    .iter()
                    .zip(second.iter())
                    .map(|(y0, y1)| y0 + (y1 - y0) * rest)
                    .collect()
            }
            _ => self.eval_multilinear(input, &strides),
        }
    }

    /// Tetrahedral interpolation over the last three input channels, with a
    /// constant offset selecting the plane of the leading channel.
    fn eval_tetra3(
        &self,
        input: &[f32],
        grid: &[usize],
        strides: &[usize],
        plane: usize,
    ) -> Vec<f32> {
        let mut base = [0usize; 3];
        let mut fraction = [0.0f32; 3];
        for channel in 0..3 {
            let value = input.get(channel).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let position = value * (grid[channel] - 1) as f32;
            let low = (position.floor() as usize).min(grid[channel] - 1);
            base[channel] = low;
            fraction[channel] = position - low as f32;
        }
        let index_of = |dx: usize, dy: usize, dz: usize| -> usize {
            plane
                + (base[0] + dx).min(grid[0] - 1) * strides[0]
                + (base[1] + dy).min(grid[1] - 1) * strides[1]
                + (base[2] + dz).min(grid[2] - 1) * strides[2]
        };
        let mut out = vec![0.0f32; self.output_channels];
        for (output, slot) in out.iter_mut().enumerate() {
            let sample = |dx: usize, dy: usize, dz: usize| {
                f32::from(self.data[index_of(dx, dy, dz) + output]) / 65535.0
            };
            let c0 = sample(0, 0, 0);
            let (c1, c2, c3) = if fraction[0] >= fraction[1] && fraction[1] >= fraction[2] {
                (
                    sample(1, 0, 0) - c0,
                    sample(1, 1, 0) - sample(1, 0, 0),
                    sample(1, 1, 1) - sample(1, 1, 0),
                )
            } else if fraction[0] >= fraction[2] && fraction[2] >= fraction[1] {
                (
                    sample(1, 0, 0) - c0,
                    sample(1, 1, 1) - sample(1, 0, 1),
                    sample(1, 0, 1) - sample(1, 0, 0),
                )
            } else if fraction[2] >= fraction[0] && fraction[0] >= fraction[1] {
                (
                    sample(1, 0, 1) - sample(0, 0, 1),
                    sample(1, 1, 1) - sample(1, 0, 1),
                    sample(0, 0, 1) - c0,
                )
            } else if fraction[1] >= fraction[0] && fraction[0] >= fraction[2] {
                (
                    sample(1, 1, 0) - sample(0, 1, 0),
                    sample(0, 1, 0) - c0,
                    sample(1, 1, 1) - sample(1, 1, 0),
                )
            } else if fraction[1] >= fraction[2] && fraction[2] >= fraction[0] {
                (
                    sample(1, 1, 1) - sample(0, 1, 1),
                    sample(0, 1, 0) - c0,
                    sample(0, 1, 1) - sample(0, 1, 0),
                )
            } else if fraction[2] >= fraction[1] && fraction[1] >= fraction[0] {
                (
                    sample(1, 1, 1) - sample(0, 1, 1),
                    sample(0, 1, 1) - sample(0, 0, 1),
                    sample(0, 0, 1) - c0,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            *slot = c0 + c1 * fraction[0] + c2 * fraction[1] + c3 * fraction[2];
        }
        out
    }

    /// Multilinear interpolation, used for the 1- and 2-channel tables that
    /// do not occur in CMYK profiles but keep the parser total.
    fn eval_multilinear(&self, input: &[f32], strides: &[usize]) -> Vec<f32> {
        let channels = self.grid.len();
        let mut base = [0usize; 4];
        let mut fraction = [0.0f32; 4];
        for channel in 0..channels.min(4) {
            let position = input.get(channel).copied().unwrap_or(0.0).clamp(0.0, 1.0)
                * (self.grid[channel] - 1) as f32;
            let low = (position.floor() as usize).min(self.grid[channel] - 1);
            base[channel] = low;
            fraction[channel] = position - low as f32;
        }
        let mut out = vec![0.0f32; self.output_channels];
        let corners = 1usize << channels;
        for corner in 0..corners {
            let mut weight = 1.0f32;
            let mut index = 0usize;
            for channel in 0..channels {
                let high = (corner >> channel) & 1;
                let coordinate = (base[channel] + high).min(self.grid[channel] - 1);
                weight *= if high == 1 {
                    fraction[channel]
                } else {
                    1.0 - fraction[channel]
                };
                index += coordinate * strides[channel];
            }
            if weight == 0.0 {
                continue;
            }
            for (output, slot) in out.iter_mut().enumerate() {
                *slot += weight * f32::from(self.data[index + output]) / 65535.0;
            }
        }
        out
    }
}

impl Matrix {
    fn apply(&self, xyz: [f32; 3]) -> [f32; 3] {
        let mut out = self.off;
        for (row, slot) in out.iter_mut().enumerate() {
            *slot += self.m[row][0] * xyz[0] + self.m[row][1] * xyz[1] + self.m[row][2] * xyz[2];
        }
        out
    }
}

fn matrix_is_identity(matrix: &Matrix) -> bool {
    if matrix.off.iter().any(|value| value.abs() > 1.0e-6) {
        return false;
    }
    for (row, values) in matrix.m.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            let expected = if row == column { 1.0 } else { 0.0 };
            if (*value - expected).abs() > 1.0e-6 {
                return false;
            }
        }
    }
    true
}

fn parse_lut(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    match tag.get(0..4)? {
        b"mft1" => parse_mft1(tag, pcs_lab),
        b"mft2" => parse_mft2(tag, pcs_lab),
        b"mAB " => parse_mab(tag, pcs_lab),
        b"mBA " => parse_mba(tag, pcs_lab),
        _ => None,
    }
}

fn parse_mft1(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    let input_channels = usize::from(*tag.get(8)?);
    let output_channels = usize::from(*tag.get(9)?);
    let grid = usize::from(*tag.get(10)?);
    if !(2..=255).contains(&grid) || !valid_channels(input_channels, output_channels) {
        return None;
    }
    // lut8Type's 3x3 matrix is inserted before the input tables and only when
    // the table takes three channels (lcms Type_LUT8_Read); a 4-channel CMYK
    // A2B table ignores it.
    let matrix = read_matrix_9(tag, 12)?;
    let mut stages = Vec::new();
    if input_channels == 3 && !matrix_is_identity(&matrix) {
        stages.push(Stage::Matrix(matrix));
    }
    let mut cursor = 48usize;
    let mut input_curves = Vec::with_capacity(input_channels);
    for _ in 0..input_channels {
        let table = read_u8_table(tag, &mut cursor, 256)?;
        input_curves.push(IccCurve::Table(table));
    }
    stages.push(Stage::Curves(input_curves));
    let clut = read_clut_u8(
        tag,
        &mut cursor,
        &vec![grid; input_channels],
        output_channels,
    )?;
    stages.push(Stage::Clut(clut));
    let mut output_curves = Vec::with_capacity(output_channels);
    for _ in 0..output_channels {
        let table = read_u8_table(tag, &mut cursor, 256)?;
        output_curves.push(IccCurve::Table(table));
    }
    stages.push(Stage::Curves(output_curves));
    Some(Lut {
        input_channels,
        output_channels,
        stages,
        code_scale: 65_280.0,
        lab_v4: false,
        pcs_lab,
    })
}

fn parse_mft2(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    let input_channels = usize::from(*tag.get(8)?);
    let output_channels = usize::from(*tag.get(9)?);
    if !valid_channels(input_channels, output_channels) {
        return None;
    }
    // lut16Type layout is fixed across ICC versions (lcms cmstypes.c
    // Type_LUT16_Read:2320-2420): u8 grid at 10, pad at 11, a 3x3 matrix at
    // 12, input/output entry counts at 48/50, then input tables -> CLUT ->
    // output tables.  Ghostscript's v4 ps_cmyk.icc confirms grid = 5 at 10.
    let grid = usize::from(*tag.get(10)?);
    if !(2..=255).contains(&grid) {
        return None;
    }
    let input_entries = usize::from(u16::from_be_bytes(tag.get(48..50)?.try_into().ok()?));
    let output_entries = usize::from(u16::from_be_bytes(tag.get(50..52)?.try_into().ok()?));
    if input_entries < 2 || output_entries < 2 || input_entries > 0x7FFF || output_entries > 0x7FFF
    {
        return None;
    }
    // The matrix is only inserted (before the input tables) when the table
    // has three input channels, matching lcms; a 4-channel A2B ignores it.
    let matrix = read_matrix_9(tag, 12)?;
    let mut stages = Vec::new();
    if input_channels == 3 && !matrix_is_identity(&matrix) {
        stages.push(Stage::Matrix(matrix));
    }
    let mut cursor = 52usize;
    let mut input_curves = Vec::with_capacity(input_channels);
    for _ in 0..input_channels {
        let table = read_u16_table(tag, &mut cursor, input_entries)?;
        input_curves.push(IccCurve::Table(table));
    }
    stages.push(Stage::Curves(input_curves));
    let clut = read_clut_u16(
        tag,
        &mut cursor,
        &vec![grid; input_channels],
        output_channels,
    )?;
    stages.push(Stage::Clut(clut));
    let mut output_curves = Vec::with_capacity(output_channels);
    for _ in 0..output_channels {
        let table = read_u16_table(tag, &mut cursor, output_entries)?;
        output_curves.push(IccCurve::Table(table));
    }
    stages.push(Stage::Curves(output_curves));
    Some(Lut {
        input_channels,
        output_channels,
        stages,
        code_scale: 65535.0,
        lab_v4: false,
        pcs_lab,
    })
}

fn parse_mab(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    let input_channels = usize::from(*tag.get(8)?);
    let output_channels = usize::from(*tag.get(9)?);
    if !valid_channels(input_channels, output_channels) {
        return None;
    }
    let offset_b = read_u32(tag, 12)? as usize;
    let offset_matrix = read_u32(tag, 16)? as usize;
    let offset_m = read_u32(tag, 20)? as usize;
    let offset_c = read_u32(tag, 24)? as usize;
    let offset_a = read_u32(tag, 28)? as usize;
    let mut stages = Vec::new();
    if offset_a != 0 {
        stages.push(Stage::Curves(read_curve_set(
            tag,
            offset_a,
            input_channels,
        )?));
    }
    if offset_c != 0 {
        stages.push(Stage::Clut(read_clut_element(
            tag,
            offset_c,
            input_channels,
            output_channels,
        )?));
    }
    if offset_m != 0 {
        stages.push(Stage::Curves(read_curve_set(
            tag,
            offset_m,
            output_channels,
        )?));
    }
    if offset_matrix != 0 {
        stages.push(Stage::Matrix(read_matrix_12(tag, offset_matrix)?));
    }
    if offset_b != 0 {
        stages.push(Stage::Curves(read_curve_set(
            tag,
            offset_b,
            output_channels,
        )?));
    }
    Some(Lut {
        input_channels,
        output_channels,
        stages,
        code_scale: 65535.0,
        lab_v4: true,
        pcs_lab,
    })
}

fn parse_mba(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    let input_channels = usize::from(*tag.get(8)?);
    let output_channels = usize::from(*tag.get(9)?);
    if !valid_channels(input_channels, output_channels) {
        return None;
    }
    let offset_b = read_u32(tag, 12)? as usize;
    let offset_matrix = read_u32(tag, 16)? as usize;
    let offset_m = read_u32(tag, 20)? as usize;
    let offset_c = read_u32(tag, 24)? as usize;
    let offset_a = read_u32(tag, 28)? as usize;
    let mut stages = Vec::new();
    if offset_b != 0 {
        stages.push(Stage::Curves(read_curve_set(
            tag,
            offset_b,
            input_channels,
        )?));
    }
    if offset_matrix != 0 {
        stages.push(Stage::Matrix(read_matrix_12(tag, offset_matrix)?));
    }
    if offset_m != 0 {
        stages.push(Stage::Curves(read_curve_set(
            tag,
            offset_m,
            input_channels,
        )?));
    }
    if offset_c != 0 {
        stages.push(Stage::Clut(read_clut_element(
            tag,
            offset_c,
            input_channels,
            output_channels,
        )?));
    }
    if offset_a != 0 {
        stages.push(Stage::Curves(read_curve_set(
            tag,
            offset_a,
            output_channels,
        )?));
    }
    Some(Lut {
        input_channels,
        output_channels,
        stages,
        code_scale: 65535.0,
        lab_v4: true,
        pcs_lab,
    })
}

fn valid_channels(input: usize, output: usize) -> bool {
    (1..=4).contains(&input) && (1..=4).contains(&output)
}

fn read_u8_table(data: &[u8], cursor: &mut usize, entries: usize) -> Option<Vec<f32>> {
    let mut table = Vec::with_capacity(entries);
    for _ in 0..entries {
        let value = *data.get(*cursor)?;
        *cursor += 1;
        table.push(f32::from(value) / 255.0);
    }
    Some(table)
}

fn read_u16_table(data: &[u8], cursor: &mut usize, entries: usize) -> Option<Vec<f32>> {
    let mut table = Vec::with_capacity(entries);
    for _ in 0..entries {
        let value = read_u16(data, *cursor)?;
        *cursor += 2;
        table.push(f32::from(value) / 65535.0);
    }
    Some(table)
}

fn read_clut_u8(
    data: &[u8],
    cursor: &mut usize,
    grid: &[usize],
    output_channels: usize,
) -> Option<Clut> {
    let total = product(grid)?.checked_mul(output_channels)?;
    let mut entries = Vec::with_capacity(total);
    for _ in 0..total {
        let value = u16::from(*data.get(*cursor)?) * 257;
        *cursor += 1;
        entries.push(value);
    }
    Some(Clut {
        grid: grid.to_vec(),
        output_channels,
        data: entries,
    })
}

fn read_clut_u16(
    data: &[u8],
    cursor: &mut usize,
    grid: &[usize],
    output_channels: usize,
) -> Option<Clut> {
    let total = product(grid)?.checked_mul(output_channels)?;
    let mut entries = Vec::with_capacity(total);
    for _ in 0..total {
        entries.push(read_u16(data, *cursor)?);
        *cursor += 2;
    }
    Some(Clut {
        grid: grid.to_vec(),
        output_channels,
        data: entries,
    })
}

/// Parses the mAB/mBA CLUT element: 16 grid bytes, a precision byte, three
/// reserved bytes, then the data (lcms cmstypes.c ReadCLUT).
fn read_clut_element(
    data: &[u8],
    offset: usize,
    input_channels: usize,
    output_channels: usize,
) -> Option<Clut> {
    let mut grid = Vec::with_capacity(input_channels);
    for channel in 0..input_channels {
        let points = usize::from(*data.get(offset + channel)?);
        if points < 2 {
            return None;
        }
        grid.push(points);
    }
    let precision = *data.get(offset + 16)?;
    let mut cursor = offset + 20;
    let total = product(&grid)?.checked_mul(output_channels)?;
    let mut entries = Vec::with_capacity(total);
    match precision {
        1 => {
            for _ in 0..total {
                let value = u16::from(*data.get(cursor)?) * 257;
                cursor += 1;
                entries.push(value);
            }
        }
        2 => {
            for _ in 0..total {
                entries.push(read_u16(data, cursor)?);
                cursor += 2;
            }
        }
        _ => return None,
    }
    Some(Clut {
        grid,
        output_channels,
        data: entries,
    })
}

fn read_curve_set(data: &[u8], offset: usize, count: usize) -> Option<Vec<IccCurve>> {
    let mut cursor = offset;
    let mut curves = Vec::with_capacity(count);
    for _ in 0..count {
        let curve = IccCurve::parse_at(data, cursor)?;
        let length = curve_element_length(data, cursor)?;
        curves.push(curve);
        cursor = cursor.checked_add(length)?;
        cursor = (cursor + 3) & !3;
    }
    Some(curves)
}

fn curve_element_length(data: &[u8], offset: usize) -> Option<usize> {
    match data.get(offset..offset + 4)? {
        b"curv" => {
            let count = read_u32(data, offset + 8)? as usize;
            Some(12 + count * 2)
        }
        b"para" => {
            let kind = read_u16(data, offset + 8)? as usize;
            let params = *[1usize, 3, 4, 5, 7].get(kind)?;
            Some(12 + params * 4)
        }
        _ => None,
    }
}

fn read_matrix_9(data: &[u8], offset: usize) -> Option<Matrix> {
    let mut m = [[0.0f32; 3]; 3];
    for (index, slot) in m.iter_mut().enumerate() {
        for (column, value) in slot.iter_mut().enumerate() {
            *value = read_i32(data, offset + (index * 3 + column) * 4)? as f32 / 65536.0;
        }
    }
    Some(Matrix { m, off: [0.0; 3] })
}

/// mAB/mBA matrix element: nine s15Fixed16 coefficients then three offsets.
fn read_matrix_12(data: &[u8], offset: usize) -> Option<Matrix> {
    let mut matrix = read_matrix_9(data, offset)?;
    for (index, slot) in matrix.off.iter_mut().enumerate() {
        *slot = read_i32(data, offset + 36 + index * 4)? as f32 / 65536.0;
    }
    Some(matrix)
}

fn product(values: &[usize]) -> Option<usize> {
    let mut total = 1usize;
    for value in values {
        total = total.checked_mul(*value)?;
    }
    Some(total)
}

fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_be_bytes(
        data.get(offset..offset + 2)?.try_into().ok()?,
    ))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed(value: f32) -> [u8; 4] {
        ((value * 65536.0).round() as i32).to_be_bytes()
    }

    fn para_identity() -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend_from_slice(b"para");
        tag.extend_from_slice(&[0u8; 4]);
        tag.extend_from_slice(&0u16.to_be_bytes());
        tag.extend_from_slice(&0u16.to_be_bytes());
        tag.extend_from_slice(&fixed(1.0));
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
        data[12..16].copy_from_slice(b"prtr");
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

    fn mft1_tag(input: usize, output: usize, grid: usize, clut: &[u8]) -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend_from_slice(b"mft1");
        tag.extend_from_slice(&[0u8; 4]);
        tag.push(input as u8);
        tag.push(output as u8);
        tag.push(grid as u8);
        tag.push(0);
        for index in 0..9 {
            let value = if index % 4 == 0 { 1.0 } else { 0.0 };
            tag.extend_from_slice(&fixed(value));
        }
        for _ in 0..input {
            for value in 0..=255u8 {
                tag.push(value);
            }
        }
        tag.extend_from_slice(clut);
        for _ in 0..output {
            for value in 0..=255u8 {
                tag.push(value);
            }
        }
        tag
    }

    fn cells(grid: usize, channels: usize) -> usize {
        grid.pow(channels as u32)
    }

    fn clut_ch0_u8(input: usize, output: usize, grid: usize, levels: &[u8]) -> Vec<u8> {
        let step = grid.pow((input - 1) as u32);
        let mut data = Vec::new();
        for cell in 0..cells(grid, input) {
            let level = levels[cell / step];
            for channel in 0..output {
                data.push(if channel == 0 { level } else { 128 });
            }
        }
        data
    }

    fn clut_constant_u8(output: usize, grid: usize, input: usize, value: [u8; 4]) -> Vec<u8> {
        let mut data = Vec::new();
        for _ in 0..cells(grid, input) {
            data.extend_from_slice(&value[..output]);
        }
        data
    }

    fn mab_tag(input: usize, output: usize, grid: usize, levels: &[u16]) -> Vec<u8> {
        let mut curves_a = Vec::new();
        for _ in 0..input {
            curves_a.extend_from_slice(&para_identity());
        }
        let mut clut = vec![0u8; 20];
        for channel in 0..input {
            clut[channel] = grid as u8;
        }
        clut[16] = 2;
        let step = grid.pow((input - 1) as u32);
        for cell in 0..cells(grid, input) {
            let level = levels[cell / step];
            for channel in 0..output {
                let value = if channel == 0 { level } else { 32896 };
                clut.extend_from_slice(&value.to_be_bytes());
            }
        }
        let mut curves_b = Vec::new();
        for _ in 0..output {
            curves_b.extend_from_slice(&para_identity());
        }
        let mut tag = vec![0u8; 32];
        tag[0..4].copy_from_slice(b"mAB ");
        tag[8] = input as u8;
        tag[9] = output as u8;
        let offset_a = tag.len();
        tag.extend_from_slice(&curves_a);
        let offset_c = tag.len();
        tag.extend_from_slice(&clut);
        let offset_b = tag.len();
        tag.extend_from_slice(&curves_b);
        tag[12..16].copy_from_slice(&(offset_b as u32).to_be_bytes());
        tag[24..28].copy_from_slice(&(offset_c as u32).to_be_bytes());
        tag[28..32].copy_from_slice(&(offset_a as u32).to_be_bytes());
        tag
    }

    fn mba_tag(input: usize, output: usize, grid: usize, levels: &[u16]) -> Vec<u8> {
        let mut curves_b = Vec::new();
        for _ in 0..input {
            curves_b.extend_from_slice(&para_identity());
        }
        let mut clut = vec![0u8; 20];
        for channel in 0..input {
            clut[channel] = grid as u8;
        }
        clut[16] = 2;
        let step = grid.pow((input - 1) as u32);
        for cell in 0..cells(grid, input) {
            let level = levels[cell / step];
            for _ in 0..output {
                clut.extend_from_slice(&level.to_be_bytes());
            }
        }
        let mut curves_a = Vec::new();
        for _ in 0..output {
            curves_a.extend_from_slice(&para_identity());
        }
        let mut tag = vec![0u8; 32];
        tag[0..4].copy_from_slice(b"mBA ");
        tag[8] = input as u8;
        tag[9] = output as u8;
        let offset_b = tag.len();
        tag.extend_from_slice(&curves_b);
        let offset_c = tag.len();
        tag.extend_from_slice(&clut);
        let offset_a = tag.len();
        tag.extend_from_slice(&curves_a);
        tag[12..16].copy_from_slice(&(offset_b as u32).to_be_bytes());
        tag[24..28].copy_from_slice(&(offset_c as u32).to_be_bytes());
        tag[28..32].copy_from_slice(&(offset_a as u32).to_be_bytes());
        tag
    }

    fn approx(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for channel in 0..3 {
            assert!(
                (actual[channel] - expected[channel]).abs() <= tolerance,
                "{actual:?} vs {expected:?}"
            );
        }
    }

    #[test]
    fn device_cmyk_profile_matches_lcms() {
        let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        else {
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
                assert!(delta.abs() <= 6, "{cmyk:?} -> {got:?}, lcms {expected:?}");
            }
        }
        let lab = transform.to_pcs([0, 0, 0, 0], 0).expect("to_pcs");
        let device = transform.from_pcs(lab, 0).expect("from_pcs");
        assert!(device.iter().all(|value| *value <= 20), "{device:?}");
    }

    #[test]
    fn mft1_a2b_interpolates_and_decodes_v2_lab() {
        let clut = clut_ch0_u8(4, 3, 2, &[0, 255]);
        let tag = mft1_tag(4, 3, 2, &clut);
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &[(b"A2B0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mft1");
        approx(
            transform.to_pcs([0, 0, 0, 0], 0).unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([128, 0, 0, 0], 0).unwrap(),
            [50.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([255, 255, 255, 255], 0).unwrap(),
            [100.0, 0.0, 0.0],
            0.6,
        );
    }

    #[test]
    fn mft1_b2a_decodes_from_pcs() {
        let clut = clut_constant_u8(4, 2, 3, [64, 128, 192, 255]);
        let tag = mft1_tag(3, 4, 2, &clut);
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &[(b"B2A0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mft1 B2A");
        assert_eq!(
            transform.from_pcs([50.0, 0.0, 0.0], 0),
            Some([64, 128, 192, 255])
        );
    }

    #[test]
    fn mab_a2b_uses_v4_lab() {
        let tag = mab_tag(4, 3, 2, &[0, 65535]);
        let profile = build_profile(0x0430_0000, b"CMYK", b"Lab ", &[(b"A2B0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mAB");
        approx(
            transform.to_pcs([0, 0, 0, 0], 0).unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([128, 0, 0, 0], 0).unwrap(),
            [50.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([255, 0, 0, 0], 0).unwrap(),
            [100.0, 0.0, 0.0],
            0.6,
        );
    }

    #[test]
    fn mba_b2a_uses_v4_lab() {
        let tag = mba_tag(3, 4, 3, &[0, 32768, 65535]);
        let profile = build_profile(0x0430_0000, b"CMYK", b"Lab ", &[(b"B2A0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mBA");
        let black = transform.from_pcs([0.0, 0.0, 0.0], 0).unwrap();
        assert!(black.iter().all(|value| *value <= 2), "{black:?}");
        assert_eq!(
            transform.from_pcs([50.0, 0.0, 0.0], 0),
            Some([128, 128, 128, 128])
        );
        let white = transform.from_pcs([100.0, 0.0, 0.0], 0).unwrap();
        assert!(white.iter().all(|value| *value >= 253), "{white:?}");
    }

    #[test]
    fn intent_selects_a2b_table_and_falls_back() {
        let table = |level: u8| {
            let clut = clut_constant_u8(3, 2, 4, [level, 128, 128, 0]);
            mft1_tag(4, 3, 2, &clut)
        };
        let profile = build_profile(
            0x0210_0000,
            b"CMYK",
            b"Lab ",
            &[
                (b"A2B0", table(0)),
                (b"A2B1", table(128)),
                (b"A2B2", table(255)),
            ],
        );
        let transform = CmykIccTransform::parse(&profile).expect("parse intents");
        approx(
            transform.to_pcs([10, 20, 30, 40], 0).unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([10, 20, 30, 40], 1).unwrap(),
            [50.196, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([10, 20, 30, 40], 2).unwrap(),
            [100.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform.to_pcs([10, 20, 30, 40], 3).unwrap(),
            [50.196, 0.0, 0.0],
            0.6,
        );

        let sparse = build_profile(
            0x0210_0000,
            b"CMYK",
            b"Lab ",
            &[(b"A2B0", table(0)), (b"A2B2", table(255))],
        );
        let sparse = CmykIccTransform::parse(&sparse).expect("parse sparse");
        approx(
            sparse.to_pcs([0, 0, 0, 0], 1).unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
    }

    #[test]
    fn link_runs_source_a2b_through_dest_b2a() {
        let source_tag = mft1_tag(4, 3, 2, &clut_constant_u8(3, 2, 4, [128, 128, 128, 0]));
        let dest_tag = mft1_tag(3, 4, 2, &clut_constant_u8(4, 2, 3, [64, 128, 192, 255]));
        let source = CmykIccTransform::parse(&build_profile(
            0x0210_0000,
            b"CMYK",
            b"Lab ",
            &[(b"A2B0", source_tag)],
        ))
        .expect("source");
        let dest = CmykIccTransform::parse(&build_profile(
            0x0210_0000,
            b"CMYK",
            b"Lab ",
            &[(b"B2A0", dest_tag)],
        ))
        .expect("dest");
        assert_eq!(
            CmykIccTransform::link(&source, &dest, [0, 0, 0, 0], 0),
            Some([64, 128, 192, 255])
        );
        assert_eq!(source.from_pcs([50.0, 0.0, 0.0], 0), None);
    }

    #[test]
    fn xyz_pcs_decodes_through_d50_lab() {
        let mut clut = Vec::new();
        for _ in 0..cells(2, 4) {
            clut.push((0.9642f32 * 128.0).round() as u8);
            clut.push(128);
            clut.push((0.8249f32 * 128.0).round() as u8);
        }
        let tag = mft1_tag(4, 3, 2, &clut);
        let profile = build_profile(0x0210_0000, b"CMYK", b"XYZ ", &[(b"A2B0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse XYZ");
        let lab = transform.to_pcs([0, 0, 0, 0], 0).unwrap();
        approx(lab, [100.0, 0.0, 0.0], 1.5);
    }

    #[test]
    fn v4_mft2_xyz_profile_matches_lcms() {
        // Ghostscript ps_cmyk.icc is ICC v4, PCS XYZ, lut16Type with a u8
        // grid at offset 10 (grid = 5), so this covers the v4 u8 layout and
        // the XYZ decode.  Reference values from
        //   transicc -i ps_cmyk.icc -o *Lab4 -t1   (relative: raw A2B0, no
        //   perceptual black-point shift, which this renderer does not do)
        let Ok(data) = std::fs::read("/usr/share/color/icc/ghostscript/ps_cmyk.icc") else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse ps_cmyk");
        let cases = [
            ([0, 0, 0, 0], [99.9988, 0.0056, -0.0012]),
            ([255, 0, 0, 0], [86.4482, -83.4049, -21.7782]),
            ([0, 255, 0, 0], [67.6005, 101.3012, -50.8163]),
            ([0, 0, 255, 0], [97.5016, -16.4784, 103.6810]),
            ([0, 0, 0, 255], [0.0000, 0.0000, 0.0000]),
            ([128, 64, 32, 16], [82.7066, -16.5563, -14.9854]),
            ([51, 102, 153, 204], [10.8861, 30.8734, 17.3287]),
        ];
        for (cmyk, expected) in cases {
            let lab = transform.to_pcs(cmyk, 0).unwrap();
            for channel in 0..3 {
                assert!(
                    (lab[channel] - expected[channel]).abs() <= 1.0,
                    "{cmyk:?} -> {lab:?}, lcms {expected:?}"
                );
            }
        }
        assert!(transform.has_reverse());
    }

    #[test]
    fn v4_mft2_xyz_reverse_matches_lcms() {
        // ps_cmyk.icc B2A0 is a lut16Type with a non-identity 3x3 matrix
        // (input channels = 3).  lcms inserts that matrix before the input
        // tables; the values below come from a cmsCreateTransform
        // Lab4 -> CMYK_8, INTENT_RELATIVE_COLORIMETRIC, flags 0.
        let Ok(data) = std::fs::read("/usr/share/color/icc/ghostscript/ps_cmyk.icc") else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse ps_cmyk");
        assert!(transform.has_reverse());
        let cases = [
            ([0.0, 0.0, 0.0], [255, 255, 255, 0]),
            ([50.0, 0.0, 0.0], [208, 208, 208, 0]),
            ([100.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([80.0, -40.0, 30.0], [164, 76, 184, 0]),
            ([20.0, 40.0, 60.0], [231, 248, 255, 0]),
        ];
        for (lab, expected) in cases {
            let device = transform.from_pcs(lab, 0).expect("from_pcs");
            for channel in 0..4 {
                let delta = i32::from(device[channel]) - i32::from(expected[channel]);
                assert!(
                    delta.abs() <= 4,
                    "Lab {lab:?} -> {device:?}, lcms {expected:?}"
                );
            }
        }
    }

    fn mft2_constant_rgb(lab: [f32; 3]) -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend_from_slice(b"mft2");
        tag.extend_from_slice(&[0u8; 4]);
        tag.push(3);
        tag.push(3);
        tag.push(2);
        tag.push(0);
        for index in 0..9 {
            let value = if index % 4 == 0 { 1.0 } else { 0.0 };
            tag.extend_from_slice(&fixed(value));
        }
        tag.extend_from_slice(&2u16.to_be_bytes());
        tag.extend_from_slice(&2u16.to_be_bytes());
        for _ in 0..3 {
            tag.extend_from_slice(&0u16.to_be_bytes());
            tag.extend_from_slice(&65535u16.to_be_bytes());
        }
        let codes = [
            (lab[0] * 652.8).round() as u16,
            ((lab[1] + 128.0) * 256.0).round() as u16,
            ((lab[2] + 128.0) * 256.0).round() as u16,
        ];
        for _ in 0..8 {
            for code in codes {
                tag.extend_from_slice(&code.to_be_bytes());
            }
        }
        for _ in 0..3 {
            tag.extend_from_slice(&0u16.to_be_bytes());
            tag.extend_from_slice(&65535u16.to_be_bytes());
        }
        tag
    }

    #[test]
    fn rgb_lut_maps_through_its_clut_and_f32_path() {
        // Every CLUT cell maps to the same Lab, so any RGB reaches the same
        // colour and the u8 and f32 entry points must agree.
        let profile = build_profile(
            0x0400_0000,
            b"RGB ",
            b"Lab ",
            &[(b"A2B0", mft2_constant_rgb([50.0, 0.0, 0.0]))],
        );
        let transform = RgbLutTransform::parse(&profile).expect("parse rgb lut");
        assert!(transform.has_forward());
        assert!(!transform.has_reverse());
        let pcs = transform.to_pcs([255, 0, 0], 0).expect("pcs");
        assert!((pcs[0] - 50.0).abs() < 0.1, "{pcs:?}");
        assert!(pcs[1].abs() < 0.1 && pcs[2].abs() < 0.1, "{pcs:?}");
        let want = crate::icc::srgb_bytes(crate::icc::lab_d50_to_srgb_f32(pcs));
        assert_eq!(transform.apply([255, 0, 0]), want);
        assert_eq!(transform.apply_f32(&[1.0, 0.0, 0.0], 0), want);
        // The CLUT is constant, so a black input reaches the same place.
        assert_eq!(transform.to_pcs([0, 0, 0], 0), Some(pcs));
    }

    #[test]
    fn cmyk_f32_input_matches_the_byte_path() {
        let Ok(data) = std::fs::read(
            "/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc",
        ) else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        for cmyk in [[0u8, 0, 0, 0], [0, 255, 0, 0], [128, 64, 32, 16], [0, 0, 0, 255]] {
            let float = cmyk.map(|value| f32::from(value) / 255.0);
            assert_eq!(transform.apply_f32(&float, 0), transform.apply(cmyk));
            let lab_byte = transform.to_pcs(cmyk, 1).expect("pcs");
            let lab_float = transform.to_pcs_f32(&float, 1).expect("pcs f32");
            for channel in 0..3 {
                assert!((lab_byte[channel] - lab_float[channel]).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn reverse_only_profile_falls_back_to_device_formula() {
        let tag = mft1_tag(3, 4, 2, &clut_constant_u8(4, 2, 3, [0, 0, 0, 0]));
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &[(b"B2A0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse reverse only");
        assert!(transform.has_reverse());
        assert!(transform.to_pcs([10, 20, 30, 40], 0).is_none());
        assert_eq!(
            transform.apply([10, 20, 30, 40]),
            crate::cmyk::to_rgb(10, 20, 30, 40)
        );
        assert_eq!(
            transform.apply_with_intent([1, 2, 3, 4], 2),
            crate::cmyk::to_rgb(1, 2, 3, 4)
        );
    }
}
