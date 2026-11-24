//! Generic ICC LUT pipeline shared by the CMYK and RGB transform types.
//!
//! Four tag types carry a device <-> PCS mapping: lut8Type (mft1), lut16Type
//! (mft2), lutAtoBType (mAB) and lutBtoAType (mBA).  ICC v4 float tags
//! (DToB0..3 / BToD0..3) are multiProcessElementType (mpet) pipelines.  This
//! module parses all of them and evaluates the stage sequence
//!
//!   mft1/mft2: input tables -> CLUT -> (matrix, XYZ only) -> output tables
//!   mAB:       A curves -> CLUT -> M curves -> (matrix, XYZ only) -> B curves
//!   mBA:       B curves -> (matrix, XYZ only) -> M curves -> CLUT -> A curves
//!   mpet:      curve set / CLUT / matrix elements in the order they appear
//!
//! and decodes the PCS using the fixed-point rules in lcms cmspcs.c.  The
//! matrix is only honoured for an XYZ PCS, as the ICC specification defines
//! it for XYZ only (ICC.1 10.10/10.11).

use crate::icc::{lab_d50_to_xyz, xyz_d50_to_lab, IccCurve, D50_WHITE};

/// One parsed LUT, as an ordered list of stages followed by a PCS encoding.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Lut {
    pub(crate) input_channels: usize,
    pub(crate) output_channels: usize,
    pub(crate) stages: Vec<Stage>,
    /// Normalised code 1.0 equals this value: 65280 (0xFF00) for lut8 Lab/PCS
    /// so that an 8-bit value expands as v << 8, 65535 otherwise.
    pub(crate) code_scale: f32,
    /// True for mAB/mBA, whose Lab PCS uses the v4 encoding.
    pub(crate) lab_v4: bool,
    pub(crate) pcs_lab: bool,
    /// True for an mpet (float) tag: the pipeline already works in the real
    /// Lab (0..100, +-128) or XYZ units of the ICC float PCS, so the fixed
    /// point decode/encode is skipped (lcms _cmsReadFloatInputTag adds the
    /// NormalizeFromLabFloat stage, cmsio1.c:265-300).
    pub(crate) pcs_float: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Stage {
    Curves(Vec<IccCurve>),
    /// Curve set from an mpet element; each curve is a segmented curve.
    MpeCurves(Vec<SegmentedCurve>),
    Clut(Clut),
    Matrix(Matrix),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Clut {
    /// Grid points per input channel.
    pub(crate) grid: Vec<usize>,
    pub(crate) output_channels: usize,
    pub(crate) data: Samples,
    /// lcms switches an output LUT with a Lab PCS to trilinear interpolation
    /// (cmsio1.c:518-534, 620-624); the default for every other table is
    /// tetrahedral for three inputs.
    pub(crate) trilinear: bool,
}

/// CLUT samples: the integer tags store normalised [0, 1] values in the range
/// of their precision, the mpet float CLUT stores real float32 values.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Samples {
    /// Entries normalised to 0..=65535, output channel last.
    U16(Vec<u16>),
    /// Entries as stored, output channel last.
    F32(Vec<f32>),
}

impl Samples {
    fn get(&self, index: usize) -> f32 {
        match self {
            Self::U16(values) => f32::from(values[index]) / 65535.0,
            Self::F32(values) => values[index],
        }
    }

    /// The raw 16-bit entry, or `None` for a float CLUT (mpet), which has no
    /// fixed-point representation.
    fn get_u16(&self, index: usize) -> Option<u16> {
        match self {
            Self::U16(values) => values.get(index).copied(),
            Self::F32(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Matrix {
    pub(crate) m: [[f32; 3]; 3],
    pub(crate) off: [f32; 3],
}

impl Lut {
    /// Switches the CLUT stages to trilinear interpolation, as lcms does for
    /// output LUTs indexed by Lab (cmsio1.c:518-534).
    pub(crate) fn use_trilinear_clut(&mut self) {
        for stage in &mut self.stages {
            if let Stage::Clut(clut) = stage {
                clut.trilinear = true;
            }
        }
    }

    /// Runs the stage sequence on a normalised input vector.
    pub(crate) fn eval(&self, input: &[f32]) -> Vec<f32> {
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
                Stage::MpeCurves(curves) => {
                    for (channel, curve) in curves.iter().enumerate() {
                        if let Some(slot) = value.get_mut(channel) {
                            *slot = curve.eval(*slot);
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

    /// Replays the stage sequence the way lcms evaluates an integer tag in
    /// its float pipeline (_LUTevalFloat, cmslut.c:1365-1384): every 16-bit
    /// tone curve quantises its input and output to a code (EvaluateCurves
    /// -> cmsEvalToneCurve16) and every 16-bit CLUT quantises to a code and
    /// interpolates with TetrahedralInterp16 / Eval4Inputs
    /// (EvaluateCLUTfloatIn16, cmslut.c:446-460), while a matrix stage
    /// stays in float64 (EvaluateMatrix, cmslut.c:312-338).
    ///
    /// This is only a black-point-detection path: it reproduces the code-level
    /// differences of the 16-bit tables that the plain eval smooths out.
    /// Returns None when a stage has no 16-bit analogue (mpet float curves,
    /// float CLUT, trilinear Lab output tables), so callers fall back to
    /// eval.
    pub(crate) fn eval_u16_fixed(&self, input: &[f32]) -> Option<Vec<f32>> {
        let mut value = input.to_vec();
        for stage in &self.stages {
            match stage {
                Stage::Curves(curves) => {
                    for (channel, curve) in curves.iter().enumerate() {
                        let slot = value.get_mut(channel)?;
                        *slot = eval_curve_u16(curve, *slot)?;
                    }
                }
                Stage::MpeCurves(_) => return None,
                Stage::Clut(clut) => {
                    let codes: Vec<u16> = value.iter().map(|v| quantize_u16(*v)).collect();
                    let output = clut.eval_u16(&codes)?;
                    value = output.iter().map(|v| f32::from(*v) / 65535.0).collect();
                }
                Stage::Matrix(matrix) => {
                    let xyz = [
                        f64::from(value.first().copied().unwrap_or(0.0)),
                        f64::from(value.get(1).copied().unwrap_or(0.0)),
                        f64::from(value.get(2).copied().unwrap_or(0.0)),
                    ];
                    value = matrix.apply_f64(xyz).iter().map(|v| *v as f32).collect();
                }
            }
        }
        Some(value)
    }

    /// Normalised pipeline output -> PCS Lab (L 0..100, a/b -128..127).
    pub(crate) fn decode_pcs(&self, output: &[f32]) -> Option<[f32; 3]> {
        let channel = |index: usize| output.get(index).copied().unwrap_or(0.0);
        if self.pcs_float {
            // Float PCS: Lab is L* 0..100 / a*b* +-128 (lcms calls this the
            // "normal Lab range", cmslut.c:1064-1088); XYZ is real XYZ.
            return if self.pcs_lab {
                Some([channel(0), channel(1), channel(2)])
            } else {
                Some(xyz_d50_to_lab([channel(0), channel(1), channel(2)]))
            };
        }
        let code = |index: usize| channel(index) * self.code_scale;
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
            Some(xyz_d50_to_lab(xyz))
        }
    }

    /// PCS Lab -> normalised pipeline input.
    pub(crate) fn encode_pcs(&self, lab: [f32; 3]) -> Vec<f32> {
        if self.pcs_float {
            return if self.pcs_lab {
                lab.to_vec()
            } else {
                lab_d50_to_xyz(lab).to_vec()
            };
        }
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
            let xyz = lab_d50_to_xyz(lab);
            [xyz[0] * 32768.0, xyz[1] * 32768.0, xyz[2] * 32768.0]
        };
        code.iter()
            .map(|value| value.clamp(0.0, 65535.0) / self.code_scale)
            .collect()
    }
}

impl Clut {
    pub(crate) fn eval(&self, input: &[f32]) -> Vec<f32> {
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
            3 if self.trilinear => self.eval_multilinear(input, &strides),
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
            let sample =
                |dx: usize, dy: usize, dz: usize| self.data.get(index_of(dx, dy, dz) + output);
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
                *slot += weight * self.data.get(index + output);
            }
        }
        out
    }

    /// 16-bit replay of the CLUT, following lcms TetrahedralInterp16
    /// (cmsintrp.c:721-857) for three inputs and Eval4Inputs
    /// (cmsintrp.c:861-1035) for four.  The 4-input case is two 3-D
    /// tetrahedra on the two leading-channel planes plus LinearInterp.
    /// Trilinear tables (Lab-PCS output LUTs) use TrilinearInterp16
    /// (cmsintrp.c:544-609); float CLUTs have no 16-bit analogue here and
    /// return None.
    fn eval_u16(&self, input: &[u16]) -> Option<Vec<u16>> {
        let channels = self.grid.len();
        if channels != 3 && channels != 4 {
            return None;
        }
        if matches!(self.data, Samples::F32(_)) {
            return None;
        }
        let mut strides = vec![0usize; channels];
        strides[channels - 1] = self.output_channels;
        for channel in (0..channels - 1).rev() {
            strides[channel] = strides[channel + 1] * self.grid[channel + 1];
        }
        if self.trilinear {
            // The trilinear flag is only set on three-input Lab-PCS output
            // tables (cmsio1.c:518-534).
            if channels != 3 {
                return None;
            }
            return self.eval_trilinear_u16(input, &self.grid, &strides);
        }
        if channels == 3 {
            return self.eval_tetra3_u16(input, &self.grid, &strides, 0, true);
        }
        let domain = (self.grid[0] - 1) as i32;
        let fixed = to_fixed_domain(i32::from(input[0]) * domain);
        let low = (fixed >> 16) as usize;
        let fraction = (fixed & 0xFFFF) as u32;
        let high = if input[0] == 0xFFFF { low } else { low + 1 };
        let first = self.eval_tetra3_u16(
            &input[1..],
            &self.grid[1..],
            &strides[1..],
            low * strides[0],
            false,
        )?;
        let second = self.eval_tetra3_u16(
            &input[1..],
            &self.grid[1..],
            &strides[1..],
            high * strides[0],
            false,
        )?;
        Some(
            first
                .iter()
                .zip(second.iter())
                .map(|(a, b)| linear_interp16(fraction, *a, *b))
                .collect(),
        )
    }

    /// lcms TrilinearInterp16 (cmsintrp.c:544-609): three successive 16-bit
    /// lerps along x, y and z.  This is the interpolation lcms installs for an
    /// output LUT whose profile PCS is Lab (cmsio1.c:518-534), and it is used
    /// by both the 16-bit and the float pipeline (`EvaluateCLUTfloatIn16`).
    fn eval_trilinear_u16(
        &self,
        input: &[u16],
        grid: &[usize],
        strides: &[usize],
    ) -> Option<Vec<u16>> {
        let mut cell = [0usize; 3];
        let mut rest = [0u32; 3];
        let mut extra = [0usize; 3];
        for channel in 0..3 {
            let domain = (grid[channel] - 1) as i32;
            let code = *input.get(channel)?;
            let fixed = to_fixed_domain(i32::from(code) * domain);
            cell[channel] = (fixed >> 16) as usize;
            rest[channel] = (fixed & 0xFFFF) as u32;
            extra[channel] = if code == 0xFFFF { 0 } else { strides[channel] };
        }
        let base = cell[0] * strides[0] + cell[1] * strides[1] + cell[2] * strides[2];
        let mut out = vec![0u16; self.output_channels];
        for (output, slot) in out.iter_mut().enumerate() {
            let sample = |dx: usize, dy: usize, dz: usize| {
                self.data
                    .get_u16(base + dx * extra[0] + dy * extra[1] + dz * extra[2] + output)
            };
            let d000 = sample(0, 0, 0)?;
            let d001 = sample(0, 0, 1)?;
            let d010 = sample(0, 1, 0)?;
            let d011 = sample(0, 1, 1)?;
            let d100 = sample(1, 0, 0)?;
            let d101 = sample(1, 0, 1)?;
            let d110 = sample(1, 1, 0)?;
            let d111 = sample(1, 1, 1)?;
            let dx00 = linear_interp16(rest[0], d000, d100);
            let dx01 = linear_interp16(rest[0], d001, d101);
            let dx10 = linear_interp16(rest[0], d010, d110);
            let dx11 = linear_interp16(rest[0], d011, d111);
            let dxy0 = linear_interp16(rest[1], dx00, dx10);
            let dxy1 = linear_interp16(rest[1], dx01, dx11);
            *slot = linear_interp16(rest[2], dxy0, dxy1);
        }
        Some(out)
    }

    /// TetrahedralInterp16 over the last three input channels (plane
    /// selects the leading-channel slice).  Differences and the rounding
    /// term use wrapping i32 exactly like lcms's CMS_NO_SANITIZE code.
    fn eval_tetra3_u16(
        &self,
        input: &[u16],
        grid: &[usize],
        strides: &[usize],
        plane: usize,
        nested: bool,
    ) -> Option<Vec<u16>> {
        let mut cell = [0usize; 3];
        let mut rest = [0u32; 3];
        let mut extra = [0usize; 3];
        for channel in 0..3 {
            let domain = (grid[channel] - 1) as i32;
            let code = *input.get(channel)?;
            let fixed = to_fixed_domain(i32::from(code) * domain);
            cell[channel] = (fixed >> 16) as usize;
            rest[channel] = (fixed & 0xFFFF) as u32;
            extra[channel] = if code == 0xFFFF { 0 } else { strides[channel] };
        }
        let base = plane + cell[0] * strides[0] + cell[1] * strides[1] + cell[2] * strides[2];
        let index_of =
            |dx: usize, dy: usize, dz: usize| base + dx * extra[0] + dy * extra[1] + dz * extra[2];
        let mut out = vec![0u16; self.output_channels];
        for (output, slot) in out.iter_mut().enumerate() {
            let sample =
                |dx: usize, dy: usize, dz: usize| self.data.get_u16(index_of(dx, dy, dz) + output);
            let c0 = i32::from(sample(0, 0, 0)?);
            // TetrahedralInterp16 (the three-input entry point) nests its
            // comparisons, while Eval4Inputs inlines the float order; the two
            // orders disagree only on exact ties but pick different edges
            // there, so the branch index has to follow the caller.
            let branch = if nested {
                if rest[0] >= rest[1] {
                    if rest[1] >= rest[2] {
                        0
                    } else if rest[2] >= rest[0] {
                        1
                    } else {
                        2
                    }
                } else if rest[0] >= rest[2] {
                    3
                } else if rest[2] >= rest[1] {
                    4
                } else {
                    5
                }
            } else if rest[0] >= rest[1] && rest[1] >= rest[2] {
                0
            } else if rest[0] >= rest[2] && rest[2] >= rest[1] {
                2
            } else if rest[2] >= rest[0] && rest[0] >= rest[1] {
                1
            } else if rest[1] >= rest[0] && rest[0] >= rest[2] {
                3
            } else if rest[1] >= rest[2] && rest[2] >= rest[0] {
                5
            } else if rest[2] >= rest[1] && rest[1] >= rest[0] {
                4
            } else {
                6
            };
            let (c1, c2, c3) = match branch {
                0 => (
                    i32::from(sample(1, 0, 0)?) - c0,
                    i32::from(sample(1, 1, 0)?) - i32::from(sample(1, 0, 0)?),
                    i32::from(sample(1, 1, 1)?) - i32::from(sample(1, 1, 0)?),
                ),
                1 => (
                    i32::from(sample(1, 0, 1)?) - i32::from(sample(0, 0, 1)?),
                    i32::from(sample(1, 1, 1)?) - i32::from(sample(1, 0, 1)?),
                    i32::from(sample(0, 0, 1)?) - c0,
                ),
                2 => (
                    i32::from(sample(1, 0, 0)?) - c0,
                    i32::from(sample(1, 1, 1)?) - i32::from(sample(1, 0, 1)?),
                    i32::from(sample(1, 0, 1)?) - i32::from(sample(1, 0, 0)?),
                ),
                3 => (
                    i32::from(sample(1, 1, 0)?) - i32::from(sample(0, 1, 0)?),
                    i32::from(sample(0, 1, 0)?) - c0,
                    i32::from(sample(1, 1, 1)?) - i32::from(sample(1, 1, 0)?),
                ),
                4 => (
                    i32::from(sample(1, 1, 1)?) - i32::from(sample(0, 1, 1)?),
                    i32::from(sample(0, 1, 1)?) - i32::from(sample(0, 0, 1)?),
                    i32::from(sample(0, 0, 1)?) - c0,
                ),
                5 => (
                    i32::from(sample(1, 1, 1)?) - i32::from(sample(0, 1, 1)?),
                    i32::from(sample(0, 1, 0)?) - c0,
                    i32::from(sample(0, 1, 1)?) - i32::from(sample(0, 1, 0)?),
                ),
                _ => (0, 0, 0),
            };
            let accumulated = c1
                .wrapping_mul(rest[0] as i32)
                .wrapping_add(c2.wrapping_mul(rest[1] as i32))
                .wrapping_add(c3.wrapping_mul(rest[2] as i32))
                .wrapping_add(0x8001);
            let rounded = accumulated.wrapping_add(accumulated >> 16) >> 16;
            *slot = c0.wrapping_add(rounded) as u16;
        }
        Some(out)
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

    /// lcms keeps matrix coefficients and its accumulator in float64 even
    /// when the surrounding pipeline is 16-bit (EvaluateMatrix,
    /// cmslut.c:312-338); the 16-bit replay uses this version.
    fn apply_f64(&self, xyz: [f64; 3]) -> [f64; 3] {
        let mut out = self.off.map(f64::from);
        for (row, slot) in out.iter_mut().enumerate() {
            *slot += f64::from(self.m[row][0]) * xyz[0]
                + f64::from(self.m[row][1]) * xyz[1]
                + f64::from(self.m[row][2]) * xyz[2];
        }
        out
    }
}

/// lcms _cmsQuickSaturateWord (lcms2_internal.h): round to the nearest code
/// with saturation, used whenever the float pipeline crosses a 16-bit stage.
fn quantize_u16(value: f32) -> u16 {
    let value = f64::from(value) * 65535.0 + 0.5;
    if value <= 0.0 {
        0
    } else if value >= 65535.0 {
        0xFFFF
    } else {
        value.floor() as u16
    }
}

/// lcms _cmsToFixedDomain (cmsintrp.c): turn a 16.16 position into 15.16
/// with the rounding that makes 0xFFFF land on the last grid cell.
fn to_fixed_domain(value: i32) -> i32 {
    value + (value + 0x7fff) / 0xffff
}

/// lcms LinearInterp (cmsintrp.c:181-187): 16-bit fixed-point lerp.
fn linear_interp16(fraction: u32, low: u16, high: u16) -> u16 {
    let difference = (i32::from(high) - i32::from(low)) as u32;
    let difference = difference.wrapping_mul(fraction).wrapping_add(0x8000);
    ((difference >> 16) + u32::from(low)) as u16
}

/// lcms cmsEvalToneCurveFloat for a 16-bit table (cmsgamma.c:1430-1446):
/// quantise the input, evaluate cmsEvalToneCurve16 / LinLerp1D
/// (cmsintrp.c:194-220), and return the normalised result.  Curves stored as
/// gamma or parametric segments are evaluated in float, as lcms does
/// (nSegments != 0), and an identity curve is a no-op.
fn eval_curve_u16(curve: &IccCurve, value: f32) -> Option<f32> {
    match curve {
        IccCurve::Identity => Some(value),
        IccCurve::Table(table) => {
            let code = quantize_u16(value);
            Some(f32::from(table_eval_u16(table, code)) / 65535.0)
        }
        IccCurve::Gamma(_) | IccCurve::Parametric { .. } => Some(curve.eval(value)),
    }
}

/// lcms LinLerp1D over a sampled table; entries are recovered from the
/// normalised values the parser kept (u16 / 65535 is exact in f32).
fn table_eval_u16(table: &[f32], code: u16) -> u16 {
    let entries = table.len();
    if entries < 2 {
        return code;
    }
    let domain = (entries - 1) as i32;
    if code == 0xFFFF || domain == 0 {
        return quantize_u16(table[entries - 1]);
    }
    let fixed = to_fixed_domain(domain * i32::from(code));
    let cell = (fixed >> 16) as usize;
    let fraction = (fixed & 0xFFFF) as u32;
    let low = quantize_u16(table[cell]);
    let high = quantize_u16(table[cell + 1]);
    linear_interp16(fraction, low, high)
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

/// Parses any LUT-bearing tag: the four integer types plus mpet.
pub(crate) fn parse_lut(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    match tag.get(0..4)? {
        b"mft1" => parse_mft1(tag, pcs_lab),
        b"mft2" => parse_mft2(tag, pcs_lab),
        b"mAB " => parse_mab(tag, pcs_lab),
        b"mBA " => parse_mba(tag, pcs_lab),
        b"mpet" => parse_mpet(tag, pcs_lab),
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
        pcs_float: false,
    })
}

fn parse_mft2(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    let input_channels = usize::from(*tag.get(8)?);
    let output_channels = usize::from(*tag.get(9)?);
    if !valid_channels(input_channels, output_channels) {
        return None;
    }
    // lut16Type layout is fixed across ICC versions (lcms cmstypes.c
    // Type_LUT16_Read):  u8 grid at 10, pad at 11, a 3x3 matrix at 12,
    // input/output entry counts at 48/50, then input tables -> CLUT ->
    // output tables.
    let grid = usize::from(*tag.get(10)?);
    if !(2..=255).contains(&grid) {
        return None;
    }
    let input_entries = usize::from(read_u16(tag, 48)?);
    let output_entries = usize::from(read_u16(tag, 50)?);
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
        // lut16Type always uses the legacy 16-bit Lab encoding; lcms appends
        // LabV2ToV4 for every lut16Type with a Lab PCS regardless of the
        // profile version (cmsio1.c:375-383).
        lab_v4: false,
        pcs_lab,
        pcs_float: false,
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
        pcs_float: false,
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
        pcs_float: false,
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
    if total > data.len().checked_sub(*cursor)? {
        return None;
    }
    let mut entries = Vec::with_capacity(total);
    for _ in 0..total {
        let value = u16::from(*data.get(*cursor)?) * 257;
        *cursor += 1;
        entries.push(value);
    }
    Some(Clut {
        grid: grid.to_vec(),
        output_channels,
        data: Samples::U16(entries),
        trilinear: false,
    })
}

fn read_clut_u16(
    data: &[u8],
    cursor: &mut usize,
    grid: &[usize],
    output_channels: usize,
) -> Option<Clut> {
    let total = product(grid)?.checked_mul(output_channels)?;
    if total.checked_mul(2)? > data.len().checked_sub(*cursor)? {
        return None;
    }
    let mut entries = Vec::with_capacity(total);
    for _ in 0..total {
        entries.push(read_u16(data, *cursor)?);
        *cursor += 2;
    }
    Some(Clut {
        grid: grid.to_vec(),
        output_channels,
        data: Samples::U16(entries),
        trilinear: false,
    })
}

/// Parses the mAB/mBA CLUT element: 16 grid bytes, a precision byte, three
/// reserved bytes, then the data (lcms cmstypes.c ReadCLUT).  ICC.1 10.10
/// defines only 1- and 2-byte precision; lcms aborts the tag read for any
/// other value (cmstypes.c:2641-2666), and so does this parser.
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
    let entry_bytes = match precision {
        1 => 1,
        2 => 2,
        _ => return None,
    };
    if total.checked_mul(entry_bytes)? > data.len().checked_sub(cursor)? {
        return None;
    }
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
        data: Samples::U16(entries),
        trilinear: false,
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

/// Reads an ICC position table (ICC.1 4.3): count (offset, size) pairs of
/// two u32 each, starting at table_start; offsets are relative to base and
/// must address data inside the tag (lcms ReadPositionTable, cmstypes.c:219).
fn read_positions(
    data: &[u8],
    base: usize,
    table_start: usize,
    count: usize,
) -> Option<Vec<(usize, usize)>> {
    let mut entries = Vec::with_capacity(count);
    for index in 0..count {
        let at = table_start + index * 8;
        let offset = read_u32(data, at)? as usize;
        let size = read_u32(data, at + 4)? as usize;
        let start = base.checked_add(offset)?;
        data.get(start..start.checked_add(size)?)?;
        entries.push((start, size));
    }
    Some(entries)
}

/// Parses a multiProcessElementType tag (DToB0..3 / BToD0..3).
///
/// Layout follows lcms Type_MPE_Read (cmstypes.c:4778): u16 input channels,
/// u16 output channels, u32 element count, a position table of 16-byte
/// entries, then the elements.  bACS/eACS elements are ignored, as lcms does.
fn parse_mpet(tag: &[u8], pcs_lab: bool) -> Option<Lut> {
    if tag.get(0..4)? != b"mpet" {
        return None;
    }
    let input_channels = usize::from(read_u16(tag, 8)?);
    let output_channels = usize::from(read_u16(tag, 10)?);
    if !(1..=15).contains(&input_channels) || !(1..=15).contains(&output_channels) {
        return None;
    }
    let count = read_u32(tag, 12)? as usize;
    let positions = read_positions(tag, 0, 16, count)?;
    let mut stages = Vec::new();
    for (offset, _size) in positions {
        match tag.get(offset..offset + 4)? {
            b"cvst" => stages.push(Stage::MpeCurves(read_mpe_curves(tag, offset)?)),
            b"matf" => stages.push(Stage::Matrix(read_mpe_matrix(tag, offset)?)),
            b"clut" => stages.push(Stage::Clut(read_mpe_clut(tag, offset)?)),
            // bACS/eACS are curve-pair elements described as "ignore" by
            // lcms SupportedMPEtypes (cmstypes.c:4715-4720).
            b"bACS" | b"eACS" => {}
            _ => return None,
        }
    }
    Some(Lut {
        input_channels,
        output_channels,
        stages,
        code_scale: 1.0,
        lab_v4: true,
        pcs_lab,
        pcs_float: true,
    })
}

fn read_mpe_curves(data: &[u8], offset: usize) -> Option<Vec<SegmentedCurve>> {
    let input_channels = usize::from(read_u16(data, offset + 8)?);
    let output_channels = usize::from(read_u16(data, offset + 10)?);
    if input_channels != output_channels || input_channels == 0 {
        return None;
    }
    let positions = read_positions(data, offset, offset + 12, input_channels)?;
    positions
        .into_iter()
        .map(|(curve_offset, _)| read_segmented_curve(data, curve_offset))
        .collect()
}

fn read_mpe_matrix(data: &[u8], offset: usize) -> Option<Matrix> {
    let input_channels = usize::from(read_u16(data, offset + 8)?);
    let output_channels = usize::from(read_u16(data, offset + 10)?);
    if input_channels != 3 || output_channels != 3 {
        return None;
    }
    let mut m = [[0.0f32; 3]; 3];
    let mut cursor = offset + 12;
    for row in &mut m {
        for value in row.iter_mut() {
            *value = read_f32(data, cursor)?;
            cursor += 4;
        }
    }
    let mut off = [0.0f32; 3];
    for slot in off.iter_mut() {
        *slot = read_f32(data, cursor)?;
        cursor += 4;
    }
    Some(Matrix { m, off })
}

fn read_mpe_clut(data: &[u8], offset: usize) -> Option<Clut> {
    let input_channels = usize::from(read_u16(data, offset + 8)?);
    let output_channels = usize::from(read_u16(data, offset + 10)?);
    if input_channels == 0 || output_channels == 0 || input_channels > 15 {
        return None;
    }
    let mut grid = Vec::with_capacity(input_channels);
    for channel in 0..input_channels {
        let points = usize::from(*data.get(offset + 12 + channel)?);
        if points < 2 {
            return None;
        }
        grid.push(points);
    }
    // An mpet CLUT is always float32; lcms MPEclut reads the entries
    // directly after the 16 dimension bytes (cmstypes.c:4629-4665).
    let mut cursor = offset + 28;
    let total = product(&grid)?.checked_mul(output_channels)?;
    if total.checked_mul(4)? > data.len().checked_sub(cursor)? {
        return None;
    }
    let mut entries = Vec::with_capacity(total);
    for _ in 0..total {
        entries.push(read_f32(data, cursor)?);
        cursor += 4;
    }
    Some(Clut {
        grid,
        output_channels,
        data: Samples::F32(entries),
        trilinear: false,
    })
}

/// One segment of an ICC segmented curve (curveSegmentType, "curf").
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CurveSegment {
    /// -inf for the first segment, +inf for the last; the segment covers
    /// (x0, x1] like lcms EvalSegmentedFn (cmsgamma.c:725-758).
    x0: f32,
    x1: f32,
    kind: SegmentKind,
}

#[derive(Clone, Debug, PartialEq)]
enum SegmentKind {
    /// Formula segment; params are the ICC parf function parameters.  lcms
    /// maps parf type 0..=2 onto curve types 6..=8 (cmstypes.c:4285).
    Formula { params: Vec<f32> },
    /// Sampled segment: points split the (x0, x1] range evenly.
    Sampled(Vec<f32>),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SegmentedCurve {
    segments: Vec<CurveSegment>,
}

impl SegmentedCurve {
    pub(crate) fn eval(&self, x: f32) -> f32 {
        for segment in self.segments.iter().rev() {
            if x > segment.x0 && x <= segment.x1 {
                return segment.eval(x);
            }
        }
        f32::NEG_INFINITY
    }
}

impl CurveSegment {
    fn eval(&self, x: f32) -> f32 {
        match &self.kind {
            SegmentKind::Sampled(points) => {
                let span = self.x1 - self.x0;
                let position = if span.is_infinite() || span == 0.0 {
                    0.0
                } else {
                    (x - self.x0) / span
                };
                let last = points.len().saturating_sub(1);
                let scaled = position.clamp(0.0, 1.0) * last as f32;
                let low = (scaled.floor() as usize).min(last.saturating_sub(1));
                let fraction = scaled - low as f32;
                points[low] * (1.0 - fraction) + points[low + 1] * fraction
            }
            SegmentKind::Formula { params } => eval_formula(params, x),
        }
    }
}

/// lcms EvalSegmentedFn formula cases 6..=8 (cmsgamma.c:593-650).
fn eval_formula(params: &[f32], x: f32) -> f32 {
    let get = |index: usize| params.get(index).copied().unwrap_or(0.0);
    match params.len() {
        // parf type 0: Y = (aX + b)^g + c
        4 => {
            let (gamma, a, b, c) = (get(0), get(1), get(2), get(3));
            let base = a * x + b;
            if gamma == 1.0 {
                base + c
            } else if base < 0.0 {
                c
            } else {
                base.powf(gamma) + c
            }
        }
        // parf type 1: Y = a * log10(b * X^g + c) + d
        5 => {
            let (gamma, a, b, c, d) = (get(0), get(1), get(2), get(3), get(4));
            let inner = b * x.powf(gamma) + c;
            if inner <= 0.0 {
                d
            } else {
                a * inner.log10() + d
            }
        }
        _ => x,
    }
}

fn read_segmented_curve(data: &[u8], offset: usize) -> Option<SegmentedCurve> {
    if data.get(offset..offset + 4)? != b"curf" {
        return None;
    }
    let n_segments = usize::from(read_u16(data, offset + 8)?);
    if n_segments == 0 {
        return None;
    }
    let mut cursor = offset + 12;
    let mut breaks = Vec::with_capacity(n_segments.saturating_sub(1));
    for _ in 0..n_segments.saturating_sub(1) {
        breaks.push(read_f32(data, cursor)?);
        cursor += 4;
    }
    let mut segments = Vec::with_capacity(n_segments);
    for index in 0..n_segments {
        let x0 = if index == 0 {
            f32::NEG_INFINITY
        } else {
            breaks[index - 1]
        };
        let x1 = if index + 1 == n_segments {
            f32::INFINITY
        } else {
            breaks[index]
        };
        let signature = data.get(cursor..cursor + 4)?;
        let kind = match signature {
            b"parf" => {
                let kind = usize::from(read_u16(data, cursor + 8)?);
                let count = *[4usize, 5, 5].get(kind)?;
                let mut params = Vec::with_capacity(count);
                for param in 0..count {
                    params.push(read_f32(data, cursor + 12 + param * 4)?);
                }
                SegmentKind::Formula { params }
            }
            b"samf" => {
                let count = read_u32(data, cursor + 8)? as usize;
                if count == 0 {
                    return None;
                }
                // lcms gives the first sampled point an implicit value of 0
                // and reads Count floats after it (cmstypes.c:4298-4315).
                let mut points = Vec::with_capacity(count + 1);
                points.push(0.0);
                for point in 0..count {
                    points.push(read_f32(data, cursor + 12 + point * 4)?);
                }
                SegmentKind::Sampled(points)
            }
            _ => return None,
        };
        let advance = match &kind {
            SegmentKind::Formula { params } => 12 + params.len() * 4,
            SegmentKind::Sampled(points) => 12 + points.len() * 4,
        };
        segments.push(CurveSegment { x0, x1, kind });
        cursor += advance;
    }
    Some(SegmentedCurve { segments })
}

fn product(values: &[usize]) -> Option<usize> {
    let mut total = 1usize;
    for value in values {
        total = total.checked_mul(*value)?;
    }
    Some(total)
}

pub(crate) fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_be_bytes(
        data.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

pub(crate) fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        data.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

pub(crate) fn read_i32(data: &[u8], offset: usize) -> Option<i32> {
    Some(i32::from_be_bytes(
        data.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

fn read_f32(data: &[u8], offset: usize) -> Option<f32> {
    Some(f32::from_be_bytes(
        data.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

// ---------------------------------------------------------------------------
// Intent helpers shared by the CMYK and RGB LUT transforms.
// ---------------------------------------------------------------------------

/// True for the absolute colorimetric rendering intent (PDF /RI 3).
pub(crate) fn is_absolute(intent: u8) -> bool {
    intent == 3
}

/// Quantises a normalised pipeline output to a byte.
pub(crate) fn quantize(value: f32) -> u8 {
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

/// lcms ComputeConversion for INTENT_ABSOLUTE_COLORIMETRIC with the default
/// adaptation state 1.0: a diagonal scaling by mediaWhite/D50 applied in XYZ
/// (cmscnvrt.c:250-269).  The destination here is the D50 PCS profile.
pub(crate) fn absolute_to_relative(lab: [f32; 3], white: [f32; 3]) -> [f32; 3] {
    let mut xyz = lab_d50_to_xyz(lab);
    for (channel, value) in xyz.iter_mut().enumerate() {
        *value *= white[channel] / D50_WHITE[channel];
    }
    xyz_d50_to_lab(xyz)
}

/// Inverse of absolute_to_relative for a PCS -> device direction.
pub(crate) fn relative_to_absolute(lab: [f32; 3], white: [f32; 3]) -> [f32; 3] {
    let mut xyz = lab_d50_to_xyz(lab);
    for (channel, value) in xyz.iter_mut().enumerate() {
        *value *= D50_WHITE[channel] / white[channel];
    }
    xyz_d50_to_lab(xyz)
}

/// lcms ComputeBlackPointCompensation (cmscnvrt.c:169-199): a diagonal
/// matrix plus offset in XYZ such that bpin maps to bpout and D50 stays put.
/// This is the PCS-connection layer lcms inserts between the input and output
/// pipelines, i.e. it runs on the XYZ both profiles share.
pub(crate) fn compensate_black(lab: [f32; 3], black_in: [f32; 3], black_out: [f32; 3]) -> [f32; 3] {
    // lcms skips the layer when both points are equal (cmscnvrt.c:395-398),
    // and skipping it also keeps the Lab round trip out of the result.
    if black_in == black_out {
        return lab;
    }
    xyz_d50_to_lab(compensate_black_xyz(
        lab_d50_to_xyz(lab),
        black_in,
        black_out,
    ))
}

/// [compensate_black] on the D50 XYZ the matrix/TRC shaper already produces.
pub(crate) fn compensate_black_xyz(
    xyz: [f32; 3],
    black_in: [f32; 3],
    black_out: [f32; 3],
) -> [f32; 3] {
    // lcms skips the layer when both points are equal (cmscnvrt.c:395-398).
    if black_in == black_out {
        return xyz;
    }
    let mut xyz = xyz;
    for (channel, value) in xyz.iter_mut().enumerate() {
        let span = black_in[channel] - D50_WHITE[channel];
        if span == 0.0 {
            continue;
        }
        let scale = (black_out[channel] - D50_WHITE[channel]) / span;
        let offset = -D50_WHITE[channel] * (black_out[channel] - black_in[channel]) / span;
        *value = scale * *value + offset;
    }
    xyz
}

/// Reads wtpt with the lcms display-profile fix: a missing tag is D50, and a
/// v2 display profile is forced to D50 (cmsio1.c:62-90).
pub(crate) fn media_white_point(data: &[u8]) -> [f32; 3] {
    match find_tag(data, b"wtpt") {
        Some(tag) => {
            let version = read_u32(data, 8).unwrap_or(0);
            if version < 0x0400_0000 && data.get(12..16) == Some(b"mntr") {
                D50_WHITE
            } else {
                parse_xyz(tag).unwrap_or(D50_WHITE)
            }
        }
        None => D50_WHITE,
    }
}

/// The device whose channels feed a LUT transform; selects the black
/// endpoint used by `BlackPointAsDarkerColorant` (cmspcs.c:707-756).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeviceKind {
    Cmyk,
    Rgb,
}

/// The fixed v4 perceptual black lcms uses for the perceptual and saturation
/// intents (include/lcms2.h:297-299).
const PERCEPTUAL_BLACK: [f32; 3] = [0.00336, 0.0034731, 0.00287];

/// The forward LUT for an intent: float tags win over the integer tables and
/// a missing intent table falls back to perceptual (cmsio1.c:336-356,
/// `_cmsReadInputLUT`).
pub(crate) fn forward_lut<'a>(
    a2b: &'a [Option<Lut>; 3],
    float: &'a [Option<Lut>; 4],
    intent: u8,
) -> Option<&'a Lut> {
    let index = if intent <= 3 { usize::from(intent) } else { 0 };
    if let Some(lut) = float[index].as_ref() {
        return Some(lut);
    }
    let table = if is_absolute(intent) { 1 } else { index };
    a2b[table].as_ref().or(a2b[0].as_ref())
}

/// The reverse LUT for an intent (cmsio1.c:588-608, `_cmsReadOutputLUT`).
pub(crate) fn reverse_lut<'a>(
    b2a: &'a [Option<Lut>; 3],
    float: &'a [Option<Lut>; 4],
    intent: u8,
) -> Option<&'a Lut> {
    let index = if intent <= 3 { usize::from(intent) } else { 0 };
    if let Some(lut) = float[index].as_ref() {
        return Some(lut);
    }
    let table = if is_absolute(intent) { 1 } else { index };
    b2a[table].as_ref().or(b2a[0].as_ref())
}

/// The table for an intent only when the profile carries that exact tag.
/// `cmsIsIntentSupported` checks the tag before black-point detection, with
/// no perceptual fallback (cmsio1.c:857-872).
fn tagged_lut<'a>(
    tables: &'a [Option<Lut>; 3],
    float: &'a [Option<Lut>; 4],
    intent: usize,
) -> Option<&'a Lut> {
    float[intent].as_ref().or(tables[intent].as_ref())
}

/// lcms `cmsDetectBlackPoint` (cmssamp.c:238-321) for intents 0/1/2, in D50
/// XYZ.  The default build leaves `CMS_USE_PROFILE_BLACK_POINT_TAG` off
/// (cmssamp.c:277), so the `bkpt` tag is never consulted: lcms detects the
/// point from the profile, and that is what the BPC matrix consumes.
pub(crate) fn detect_black_points(
    device: DeviceKind,
    version: u32,
    class: &[u8; 4],
    a2b: &[Option<Lut>; 3],
    a2b_float: &[Option<Lut>; 4],
    b2a: &[Option<Lut>; 3],
    b2a_float: &[Option<Lut>; 4],
) -> [[f32; 3]; 3] {
    // Device-links, abstract and named-colour profiles have no black point
    // (cmssamp.c:243-250).
    if class == b"link" || class == b"abst" || class == b"nmcl" {
        return [[0.0; 3]; 3];
    }
    let mut points = [[0.0f32; 3]; 3];
    for (intent, slot) in points.iter_mut().enumerate() {
        *slot = detect_black_point(
            device,
            version,
            class,
            a2b,
            a2b_float,
            b2a,
            b2a_float,
            intent as u8,
        );
    }
    points
}

fn detect_black_point(
    device: DeviceKind,
    version: u32,
    class: &[u8; 4],
    a2b: &[Option<Lut>; 3],
    a2b_float: &[Option<Lut>; 4],
    b2a: &[Option<Lut>; 3],
    b2a_float: &[Option<Lut>; 4],
    intent: u8,
) -> [f32; 3] {
    // v4 perceptual and saturation use a fixed black point
    // (cmssamp.c:261-274).  A matrix-shaper profile instead reports its
    // darker colorant; these transforms are built from A2B/B2A tags, and a
    // profile carrying both pairs is treated as LUT-only here.
    if version >= 0x0400_0000 && (intent == 0 || intent == 2) {
        return PERCEPTUAL_BLACK;
    }
    // A v2 output CMYK profile discounts ink limiting with a perceptual
    // round trip (cmssamp.c:151-186 and 313-317).
    if intent == 1 && class == b"prtr" && device == DeviceKind::Cmyk {
        return perceptual_black_roundtrip(version, a2b, a2b_float, b2a, b2a_float);
    }
    // BlackPointAsDarkerColorant (cmssamp.c:64-147).
    let Some(lut) = tagged_lut(a2b, a2b_float, usize::from(intent)) else {
        return [0.0; 3];
    };
    let black: &[f32] = match device {
        DeviceKind::Cmyk => &[1.0, 1.0, 1.0, 1.0],
        DeviceKind::Rgb => &[0.0, 0.0, 0.0],
    };
    let Some(lab) = lut.decode_pcs(&lut.eval(black)) else {
        return [0.0; 3];
    };
    let lightness = if lab[0] > 95.0 || lab[0] < 0.0 {
        0.0
    } else {
        lab[0].min(50.0)
    };
    lab_d50_to_xyz([lightness, lab[1], lab[2]])
}

/// lcms `cmsDetectDestinationBlackPoint` (cmssamp.c:399-596) for intents
/// 0/1/2, in D50 XYZ.  This is Adobe's published black point compensation
/// algorithm: a Lab ramp is pushed through the profile round trip and the
/// black point is either the initial guess (when the mid range is straight)
/// or the vertex of a least-squares quadratic fitted to the shadow ramp.
pub(crate) fn detect_destination_black_points(
    device: DeviceKind,
    version: u32,
    class: &[u8; 4],
    a2b: &[Option<Lut>; 3],
    a2b_float: &[Option<Lut>; 4],
    b2a: &[Option<Lut>; 3],
    b2a_float: &[Option<Lut>; 4],
) -> [[f32; 3]; 3] {
    // Device-links, abstract and named-colour profiles have no black point
    // (cmssamp.c:414-421).
    if class == b"link" || class == b"abst" || class == b"nmcl" {
        return [[0.0; 3]; 3];
    }
    let mut points = [[0.0f32; 3]; 3];
    for (intent, slot) in points.iter_mut().enumerate() {
        *slot = detect_destination_black_point(
            device,
            version,
            class,
            a2b,
            a2b_float,
            b2a,
            b2a_float,
            intent as u8,
        );
    }
    points
}

fn detect_destination_black_point(
    device: DeviceKind,
    version: u32,
    class: &[u8; 4],
    a2b: &[Option<Lut>; 3],
    a2b_float: &[Option<Lut>; 4],
    b2a: &[Option<Lut>; 3],
    b2a_float: &[Option<Lut>; 4],
    intent: u8,
) -> [f32; 3] {
    if intent > 2 {
        return [0.0; 3];
    }
    // v4 perceptual and saturation carry the fixed perceptual black
    // (cmssamp.c:434-449).
    if version >= 0x0400_0000 && (intent == 0 || intent == 2) {
        return PERCEPTUAL_BLACK;
    }
    // The Adobe branch only runs for a usable output CLUT.  lcms checks the
    // lut16/lut8 B2A tag for *this* intent with no perceptual fallback
    // (cmsio1.c:858 via cmsIsCLUT); otherwise the point is handled as an
    // input-side profile (cmssamp.c:451-457).
    if !matches!(b2a.get(usize::from(intent)), Some(Some(_))) {
        return detect_black_point(
            device, version, class, a2b, a2b_float, b2a, b2a_float, intent,
        );
    }
    // First guess: relative colorimetric starts from the source black point,
    // perceptual and saturation start from Lab zero (cmssamp.c:459-479).
    let initial = if intent == 1 {
        xyz_d50_to_lab(detect_black_point(
            device, version, class, a2b, a2b_float, b2a, b2a_float, 1,
        ))
    } else {
        [0.0; 3]
    };
    let astar = initial[1].clamp(-50.0, 50.0);
    let bstar = initial[2].clamp(-50.0, 50.0);
    let mut in_ramp = [0.0f64; 256];
    let mut out_ramp = [0.0f64; 256];
    for (l, slot) in out_ramp.iter_mut().enumerate() {
        let lab = [l as f32 * 100.0 / 255.0, astar, bstar];
        let Some(back) = roundtrip_lab(version, a2b, a2b_float, b2a, b2a_float, intent, lab) else {
            return [0.0; 3];
        };
        in_ramp[l] = f64::from(lab[0]);
        *slot = f64::from(back[0]);
    }
    // Make the round-trip curve monotonic (cmssamp.c:509-511).
    for l in (1..255).rev() {
        out_ramp[l] = out_ramp[l].min(out_ramp[l + 1]);
    }
    if !(out_ramp[0] < out_ramp[255]) {
        return [0.0; 3];
    }
    let min_l = out_ramp[0];
    let max_l = out_ramp[255];
    // Test for a straight mid range, relative colorimetric only
    // (cmssamp.c:525-547).  A straight round trip means the initial guess
    // already is the destination black point.
    if intent == 1 {
        let mut straight = true;
        for l in 0..256 {
            let low_end = in_ramp[l] <= min_l + 0.2 * (max_l - min_l);
            let close = (in_ramp[l] - out_ramp[l]).abs() < 4.0;
            if !(low_end || close) {
                straight = false;
                break;
            }
        }
        if straight {
            return lab_d50_to_xyz(initial);
        }
    }
    // Fit a quadratic to the shadow section and take its vertex
    // (cmssamp.c:549-596).
    let span = max_l - min_l;
    let (lo, hi) = if intent == 1 {
        (0.1, 0.5)
    } else {
        (0.03, 0.25)
    };
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for l in 0..256 {
        let y = (out_ramp[l] - min_l) / span;
        if y >= lo && y < hi {
            xs.push(in_ramp[l]);
            ys.push(y);
        }
    }
    if xs.len() < 3 {
        return [0.0; 3];
    }
    let lightness = root_of_least_squares_quadratic(&xs, &ys);
    lab_d50_to_xyz([lightness as f32, initial[1], initial[2]])
}

/// lcms `BlackPointUsingPerceptualBlack` (cmssamp.c:151-186): the
/// perceptual round trip of device black, clipped to L* 50 and neutralised.
fn perceptual_black_roundtrip(
    version: u32,
    a2b: &[Option<Lut>; 3],
    a2b_float: &[Option<Lut>; 4],
    b2a: &[Option<Lut>; 3],
    b2a_float: &[Option<Lut>; 4],
) -> [f32; 3] {
    let lab = roundtrip_lab(version, a2b, a2b_float, b2a, b2a_float, 0, [0.0; 3]);
    let lab = match lab {
        Some(lab) => lab,
        None => return [0.0; 3],
    };
    // Clip to a plausible black and force it neutral (cmssamp.c:173-175).
    lab_d50_to_xyz([lab[0].min(50.0), 0.0, 0.0])
}

/// A PCS Lab round trip through a profile, i.e. lcms `CreateRoundtripXForm`
/// (cmssamp.c:41-62): Lab4 -> B2A(intent) -> A2B(relative) -> Lab4.
///
/// An integer tag pair is replayed with the 16-bit stage code
/// (`eval_u16_fixed`), which is what lcms really evaluates inside the
/// double-typed round-trip transform.  This holds for a Lab PCS too: the
/// Lab4 connection space is normalized to L/100 and (ab+128)/255, and lcms
/// inserts `_cmsStageAllocLabV4ToV2`/`LabV2ToV4` around a lut16Type tag
/// (cmsio1.c:375-379, 631-636), which is exactly the v2 encode/decode that
/// `encode_pcs`/`decode_pcs` apply.  A Lab-PCS mAB/mBA tag needs no matrix
/// (it is written in the v4 encoding), and `lab_v4` already selects that
/// branch.  The float fallback below stays for mpet tags and keeps the v4
/// Lab quantisation, where a*=0 is 0x8080 rather than 0x8000
/// (cmspcs.c:306-316); `lab4_encode` reproduces that before the table sees
/// the value.
fn roundtrip_lab(
    version: u32,
    a2b: &[Option<Lut>; 3],
    a2b_float: &[Option<Lut>; 4],
    b2a: &[Option<Lut>; 3],
    b2a_float: &[Option<Lut>; 4],
    intent: u8,
    lab: [f32; 3],
) -> Option<[f32; 3]> {
    let out = reverse_lut(b2a, b2a_float, intent)?;
    let input = forward_lut(a2b, a2b_float, 1)?;
    // _cmsLinkProfiles forces BPC on v4 profiles in perceptual and saturation
    // (cmscnvrt.c:1129-1134).  In the round trip the source profile is the
    // Lab4 abstract identity (black point zero) and the destination is this
    // profile's fixed v4 perceptual black.
    let target = if version >= 0x0400_0000 && (intent == 0 || intent == 2) {
        compensate_black(lab, [0.0; 3], PERCEPTUAL_BLACK)
    } else {
        lab
    };
    // An integer pipeline is replayed with the per-stage 16-bit code of
    // lcms's float evaluator: Lab2XYZ itself is a float formula
    // (EvaluateLab2XYZ, cmslut.c:959-984), but every table curve and CLUT
    // still quantises to 16 bits (cmsEvalToneCurveFloat ->
    // cmsEvalToneCurve16 for a 16-bit table, EvaluateCLUTfloatIn16 ->
    // TetrahedralInterp16, or TrilinearInterp16 for a Lab-PCS output LUT).
    // That code-level rounding is what lifts the detected black point from
    // the float result toward lcms's.
    if !out.pcs_float && !input.pcs_float {
        let fixed = || {
            let device = out.eval_u16_fixed(&out.encode_pcs(target))?;
            input.decode_pcs(&input.eval_u16_fixed(&device)?)
        };
        if let Some(lab) = fixed() {
            return Some(lab);
        }
    }
    let lab = lab4_encode(lab);
    let lab = if version >= 0x0400_0000 && (intent == 0 || intent == 2) {
        compensate_black(lab, [0.0; 3], PERCEPTUAL_BLACK)
    } else {
        lab
    };
    let device = out.eval(&out.encode_pcs(lab));
    input.decode_pcs(&input.eval(&device))
}

/// The 16-bit v4 Lab encoding used by lcms `cmsFloat2LabEncoded`
/// (cmspcs.c:306-316): L is L*655.35, a/b are (ab+128)*257, each rounded and
/// saturated.  The float Lab2XYZ stage reads the packed codes back as
/// `code/65535*255-128` (cmslut.c:959-966), so an exact a*=0 comes back as
/// the small nonzero 32896/65535*255-128.
fn lab4_encode(lab: [f32; 3]) -> [f32; 3] {
    let lightness = quick_saturate_word(f64::from(lab[0].clamp(0.0, 100.0)) * 655.35);
    let astar = quick_saturate_word((f64::from(lab[1].clamp(-128.0, 127.0)) + 128.0) * 257.0);
    let bstar = quick_saturate_word((f64::from(lab[2].clamp(-128.0, 127.0)) + 128.0) * 257.0);
    [
        f64::from(lightness) / 65535.0 * 100.0,
        f64::from(astar) / 65535.0 * 255.0 - 128.0,
        f64::from(bstar) / 65535.0 * 255.0 - 128.0,
    ]
    .map(|value| value as f32)
}

/// lcms `_cmsQuickSaturateWord` (lcms2_internal.h:188-195).
fn quick_saturate_word(value: f64) -> u16 {
    let value = value + 0.5;
    if value <= 0.0 {
        return 0;
    }
    if value >= 65535.0 {
        return 0xFFFF;
    }
    value.floor() as u16
}

/// lcms `RootOfLeastSquaresFitQuadraticCurve` (cmssamp.c:329-395).
fn root_of_least_squares_quadratic(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 4 || x.len() != y.len() {
        return 0.0;
    }
    let (mut sum_x, mut sum_x2, mut sum_x3, mut sum_x4) = (0.0, 0.0, 0.0, 0.0);
    let (mut sum_y, mut sum_yx, mut sum_yx2) = (0.0, 0.0, 0.0);
    for (xn, yn) in x.iter().zip(y.iter()) {
        sum_x += xn;
        sum_x2 += xn * xn;
        sum_x3 += xn * xn * xn;
        sum_x4 += xn * xn * xn * xn;
        sum_y += yn;
        sum_yx += yn * xn;
        sum_yx2 += yn * xn * xn;
    }
    let n = x.len() as f64;
    let matrix = [
        [n, sum_x, sum_x2],
        [sum_x, sum_x2, sum_x3],
        [sum_x2, sum_x3, sum_x4],
    ];
    let Some(solution) = solve3(matrix, [sum_y, sum_yx, sum_yx2]) else {
        return 0.0;
    };
    let (c, b, a) = (solution[0], solution[1], solution[2]);
    if a.abs() < 1.0e-10 {
        if b.abs() < 1.0e-10 {
            return 0.0;
        }
        return (-c / b).clamp(0.0, 50.0);
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant <= 0.0 {
        return 0.0;
    }
    ((-b + discriminant.sqrt()) / (2.0 * a)).clamp(0.0, 50.0)
}

/// Solves a 3x3 system the way `_cmsMAT3solve` does (cmsmtrx.c:129-166).
fn solve3(matrix: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let c0 = matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1];
    let c1 = -matrix[1][0] * matrix[2][2] + matrix[1][2] * matrix[2][0];
    let c2 = matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0];
    let det = matrix[0][0] * c0 + matrix[0][1] * c1 + matrix[0][2] * c2;
    if det.abs() < 1.0e-4 {
        return None;
    }
    let inverse = [
        [
            c0 / det,
            (matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2]) / det,
            (matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]) / det,
        ],
        [
            c1 / det,
            (matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]) / det,
            (matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]) / det,
        ],
        [
            c2 / det,
            (matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1]) / det,
            (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) / det,
        ],
    ];
    Some([
        inverse[0][0] * rhs[0] + inverse[0][1] * rhs[1] + inverse[0][2] * rhs[2],
        inverse[1][0] * rhs[0] + inverse[1][1] * rhs[1] + inverse[1][2] * rhs[2],
        inverse[2][0] * rhs[0] + inverse[2][1] * rhs[1] + inverse[2][2] * rhs[2],
    ])
}

pub(crate) fn find_tag<'a>(data: &'a [u8], wanted: &[u8; 4]) -> Option<&'a [u8]> {
    let tags = read_u32(data, 128)? as usize;
    for index in 0..tags {
        let entry = 132 + index * 12;
        if data.get(entry..entry + 4)? != wanted {
            continue;
        }
        let offset = read_u32(data, entry + 4)? as usize;
        let size = read_u32(data, entry + 8)? as usize;
        return data.get(offset..offset.checked_add(size)?);
    }
    None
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
