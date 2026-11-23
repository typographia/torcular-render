//! Three-channel ICC transforms (RGB LUT profiles).
//!
//! An RGB profile can carry A2B/B2A LUT tags instead of (or in addition to)
//! a matrix/TRC pair.  This type mirrors [CmykIccTransform] for three input
//! channels; [crate::icc::IccTransform] stays the matrix/TRC path.

use crate::icc::lut::{
    absolute_to_relative, compensate_black, detect_black_points, detect_destination_black_points,
    forward_lut, media_white_point, parse_lut, quantize, read_u32, relative_to_absolute,
    reverse_lut, DeviceKind, Lut,
};
use crate::icc::{lab_d50_to_srgb_f32, srgb_bytes};
use crate::{Bpc, SRGB_TARGET_VERSION};

/// A parsed RGB LUT profile: A2B (device -> PCS) and B2A (PCS -> device)
/// tables per intent, plus the float mpet tables of ICC v4.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbLutTransform {
    a2b: [Option<Lut>; 3],
    b2a: [Option<Lut>; 3],
    /// DToB0..DToB3 / BToD0..BToD3: lcms prefers these over the integer
    /// tables when present (cmsio1.c:341-347); mpet floats only.  A
    /// lutAtoBType CLUT with a byte precision other than the 1/2 that ICC.1
    /// 10.10 defines is rejected like lcms does (cmstypes.c:2641-2666).
    a2b_float: [Option<Lut>; 4],
    b2a_float: [Option<Lut>; 4],
    white: [f32; 3],
    /// Detected source black point (D50 XYZ) for intents 0/1/2, as
    /// cmsDetectBlackPoint computes it; the bkpt tag is not used by lcms'
    /// default build.
    black: [[f32; 3]; 3],
    /// Destination black point (D50 XYZ) for intents 0/1/2, as
    /// cmsDetectDestinationBlackPoint computes it.
    dest_black: [[f32; 3]; 3],
    /// Encoded ICC version; lcms forces BPC for v4 under intent 0/2.
    version: u32,
}

impl RgbLutTransform {
    /// Parses an RGB LUT profile.  Matrix/TRC profiles have no A2B tag and
    /// return None so the caller keeps [crate::icc::IccTransform].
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
        let mut a2b_float: [Option<Lut>; 4] = [None, None, None, None];
        let mut b2a_float: [Option<Lut>; 4] = [None, None, None, None];
        for index in 0..tags {
            let entry = 132 + index * 12;
            let signature = data.get(entry..entry + 4)?;
            let offset = read_u32(data, entry + 4)? as usize;
            let size = read_u32(data, entry + 8)? as usize;
            let end = offset.checked_add(size)?;
            let tag = data.get(offset..end)?;
            let (forward, intent, float) = match signature {
                b"A2B0" => (true, 0usize, false),
                b"A2B1" => (true, 1, false),
                b"A2B2" => (true, 2, false),
                b"B2A0" => (false, 0, false),
                b"B2A1" => (false, 1, false),
                b"B2A2" => (false, 2, false),
                b"D2B0" => (true, 0, true),
                b"D2B1" => (true, 1, true),
                b"D2B2" => (true, 2, true),
                b"D2B3" => (true, 3, true),
                b"B2D0" => (false, 0, true),
                b"B2D1" => (false, 1, true),
                b"B2D2" => (false, 2, true),
                b"B2D3" => (false, 3, true),
                _ => continue,
            };
            let Some(mut lut) = parse_lut(tag, pcs_lab) else {
                continue;
            };
            if lut.input_channels != 3 || lut.output_channels != 3 {
                continue;
            }
            // A lut-based output table with a Lab PCS is evaluated with
            // trilinear interpolation in lcms (cmsio1.c:620-624).
            if !forward && pcs_lab && !lut.pcs_float {
                lut.use_trilinear_clut();
            }
            if float {
                if forward {
                    a2b_float[intent] = Some(lut);
                } else {
                    b2a_float[intent] = Some(lut);
                }
            } else if forward {
                a2b[intent] = Some(lut);
            } else {
                b2a[intent] = Some(lut);
            }
        }
        if a2b.iter().all(Option::is_none)
            && b2a.iter().all(Option::is_none)
            && a2b_float.iter().all(Option::is_none)
            && b2a_float.iter().all(Option::is_none)
        {
            return None;
        }
        let version = read_u32(data, 8)?;
        let class = data.get(12..16)?.try_into().ok()?;
        let black = detect_black_points(
            DeviceKind::Rgb,
            version,
            class,
            &a2b,
            &a2b_float,
            &b2a,
            &b2a_float,
        );
        let dest_black = detect_destination_black_points(
            DeviceKind::Rgb,
            version,
            class,
            &a2b,
            &a2b_float,
            &b2a,
            &b2a_float,
        );
        Some(Self {
            a2b,
            b2a,
            a2b_float,
            b2a_float,
            white: media_white_point(data),
            black,
            dest_black,
            version,
        })
    }

    /// Whether the profile can map device RGB to the PCS.
    pub fn has_forward(&self) -> bool {
        self.a2b.iter().any(Option::is_some) || self.a2b_float.iter().any(Option::is_some)
    }

    /// Whether the profile can map the PCS back to device RGB.
    pub fn has_reverse(&self) -> bool {
        self.b2a.iter().any(Option::is_some) || self.b2a_float.iter().any(Option::is_some)
    }

    /// Device RGB -> sRGB using intent 0 (perceptual) and the Bpc default
    /// policy.
    pub fn apply(&self, rgb: [u8; 3]) -> [u8; 3] {
        self.apply_with_intent(rgb, 0)
    }

    /// Device RGB -> sRGB using the selected rendering intent and the Bpc
    /// default policy.
    pub fn apply_with_intent(&self, rgb: [u8; 3], intent: u8) -> [u8; 3] {
        self.apply_with_policy(rgb, intent, Bpc::Default)
    }

    /// Device RGB -> sRGB with an explicit black point compensation flag
    /// (cmsFLAGS_BLACKPOINTCOMPENSATION; the destination is sRGB/D50 with a
    /// zero black point, the source uses the detected black point).
    pub fn apply_with_options(&self, rgb: [u8; 3], intent: u8, bpc: bool) -> [u8; 3] {
        self.apply_with_policy(rgb, intent, Bpc::from_flag(bpc))
    }

    /// Device RGB -> sRGB under a Bpc policy.
    pub fn apply_with_policy(&self, rgb: [u8; 3], intent: u8, bpc: Bpc) -> [u8; 3] {
        let input = [
            f32::from(rgb[0]) / 255.0,
            f32::from(rgb[1]) / 255.0,
            f32::from(rgb[2]) / 255.0,
        ];
        match self.pcs_from_f32(&input, intent, bpc) {
            Some(lab) => srgb_bytes(lab_d50_to_srgb_f32(lab)),
            None => [0, 0, 0],
        }
    }

    /// Device RGB -> PCS Lab (L 0..100, a/b -128..127) with the Bpc default
    /// policy.
    pub fn to_pcs(&self, rgb: [u8; 3], intent: u8) -> Option<[f32; 3]> {
        self.to_pcs_with_policy(rgb, intent, Bpc::Default)
    }

    /// Device RGB -> PCS Lab under a Bpc policy.
    pub fn to_pcs_with_policy(&self, rgb: [u8; 3], intent: u8, bpc: Bpc) -> Option<[f32; 3]> {
        let input = [
            f32::from(rgb[0]) / 255.0,
            f32::from(rgb[1]) / 255.0,
            f32::from(rgb[2]) / 255.0,
        ];
        self.pcs_from_f32(&input, intent, bpc)
    }

    /// Device RGB (channels normalised to 0..1) -> PCS Lab without an 8-bit
    /// round trip.  Extra input entries are ignored.
    pub fn to_pcs_f32(&self, rgb: &[f32], intent: u8) -> Option<[f32; 3]> {
        self.pcs_from_f32(rgb, intent, Bpc::Default)
    }

    /// Device RGB (channels normalised to 0..1) -> sRGB bytes with the Bpc
    /// default policy.
    pub fn apply_f32(&self, rgb: &[f32], intent: u8) -> [u8; 3] {
        self.apply_f32_with_policy(rgb, intent, Bpc::Default)
    }

    /// Float-input counterpart of [apply_with_options](Self::apply_with_options).
    pub fn apply_f32_with_options(&self, rgb: &[f32], intent: u8, bpc: bool) -> [u8; 3] {
        self.apply_f32_with_policy(rgb, intent, Bpc::from_flag(bpc))
    }

    /// Float-input counterpart of [apply_with_policy].
    pub fn apply_f32_with_policy(&self, rgb: &[f32], intent: u8, bpc: Bpc) -> [u8; 3] {
        match self.pcs_from_f32(rgb, intent, bpc) {
            Some(lab) => srgb_bytes(lab_d50_to_srgb_f32(lab)),
            None => [0, 0, 0],
        }
    }

    /// PCS Lab -> device RGB.  None when the profile has no B2A table.  Uses
    /// the Bpc default policy.
    pub fn from_pcs(&self, lab: [f32; 3], intent: u8) -> Option<[u8; 3]> {
        self.from_pcs_with_policy(lab, intent, Bpc::Default)
    }

    /// PCS Lab -> device RGB with an explicit black point compensation flag.
    /// The source is the D50 PCS (black point zero), the destination profile.
    pub fn from_pcs_with_options(&self, lab: [f32; 3], intent: u8, bpc: bool) -> Option<[u8; 3]> {
        self.from_pcs_with_policy(lab, intent, Bpc::from_flag(bpc))
    }

    /// PCS Lab -> device RGB under a Bpc policy.
    pub fn from_pcs_with_policy(&self, lab: [f32; 3], intent: u8, bpc: Bpc) -> Option<[u8; 3]> {
        let lut = self.reverse_lut(intent)?;
        let lab = if intent == 3 {
            relative_to_absolute(lab, self.white)
        } else if bpc.enabled(self.version, intent) {
            compensate_black(lab, [0.0; 3], self.dest_black_for(intent))
        } else {
            lab
        };
        let input = lut.encode_pcs(lab);
        let output = lut.eval(&input);
        if output.len() < 3 {
            return None;
        }
        Some([
            quantize(output[0]),
            quantize(output[1]),
            quantize(output[2]),
        ])
    }

    fn pcs_from_f32(&self, rgb: &[f32], intent: u8, bpc: Bpc) -> Option<[f32; 3]> {
        if rgb.len() < 3 {
            return None;
        }
        let lut = self.forward_lut(intent)?;
        let output = lut.eval(&rgb[..3]);
        let lab = lut.decode_pcs(&output)?;
        Some(if intent == 3 {
            absolute_to_relative(lab, self.white)
        } else if bpc.enabled(SRGB_TARGET_VERSION, intent) {
            // This half of the pipeline ends at pdfium's v4 sRGB target, so
            // the default policy keys on that version, not on the profile's.
            compensate_black(lab, self.black_for(intent), [0.0; 3])
        } else {
            lab
        })
    }

    /// The detected source black point for an intent (cmssamp.c:238-321).
    fn black_for(&self, intent: u8) -> [f32; 3] {
        self.black[usize::from(intent.min(2))]
    }

    /// The detected destination black point for an intent
    /// (cmsDetectDestinationBlackPoint, cmssamp.c:399-596).
    fn dest_black_for(&self, intent: u8) -> [f32; 3] {
        self.dest_black[usize::from(intent.min(2))]
    }

    fn forward_lut(&self, intent: u8) -> Option<&Lut> {
        forward_lut(&self.a2b, &self.a2b_float, intent)
    }

    fn reverse_lut(&self, intent: u8) -> Option<&Lut> {
        reverse_lut(&self.b2a, &self.b2a_float, intent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::icc::lut::compensate_black;
    use crate::icc::{lab_d50_to_xyz, xyz_d50_to_lab};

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
        class: &[u8; 4],
        pcs: &[u8; 4],
        tags: &[(&[u8; 4], Vec<u8>)],
    ) -> Vec<u8> {
        let mut data = vec![0u8; 132];
        data[8..12].copy_from_slice(&version.to_be_bytes());
        data[12..16].copy_from_slice(class);
        data[16..20].copy_from_slice(b"RGB ");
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
        let size = (data.len() as u32).to_be_bytes();
        data[0..4].copy_from_slice(&size);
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

    /// A 3->3 CLUT whose first output channel follows the most significant
    /// input channel (0..=255 -> 0..=255), the other channels constant 128.
    fn clut_rgb_u8(grid: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for cell in 0..cells(grid, 3) {
            let first = cell / (grid * grid);
            let level = (first * 255 / (grid - 1)) as u8;
            data.extend_from_slice(&[level, 128, 128]);
        }
        data
    }

    fn mab_tag_rgb(grid: usize, levels: &[u16]) -> Vec<u8> {
        let mut curves_a = Vec::new();
        for _ in 0..3 {
            curves_a.extend_from_slice(&para_identity());
        }
        let mut clut = vec![0u8; 20];
        for channel in 0..3 {
            clut[channel] = grid as u8;
        }
        clut[16] = 2;
        let step = grid * grid;
        for cell in 0..cells(grid, 3) {
            let level = levels[cell / step];
            clut.extend_from_slice(&level.to_be_bytes());
            clut.extend_from_slice(&0u16.to_be_bytes());
            clut.extend_from_slice(&0u16.to_be_bytes());
        }
        let mut curves_m = Vec::new();
        let mut curves_b = Vec::new();
        for _ in 0..3 {
            curves_m.extend_from_slice(&para_identity());
            curves_b.extend_from_slice(&para_identity());
        }
        let mut tag = vec![0u8; 32];
        tag[0..4].copy_from_slice(b"mAB ");
        tag[8] = 3;
        tag[9] = 3;
        let offset_a = tag.len();
        tag.extend_from_slice(&curves_a);
        let offset_c = tag.len();
        tag.extend_from_slice(&clut);
        let offset_m = tag.len();
        tag.extend_from_slice(&curves_m);
        let offset_b = tag.len();
        tag.extend_from_slice(&curves_b);
        tag[12..16].copy_from_slice(&(offset_b as u32).to_be_bytes());
        tag[20..24].copy_from_slice(&(offset_m as u32).to_be_bytes());
        tag[24..28].copy_from_slice(&(offset_c as u32).to_be_bytes());
        tag[28..32].copy_from_slice(&(offset_a as u32).to_be_bytes());
        tag
    }

    fn mpet_curve_identity() -> Vec<u8> {
        let mut curve = Vec::new();
        curve.extend_from_slice(b"curf");
        curve.extend_from_slice(&[0u8; 4]);
        curve.extend_from_slice(&1u16.to_be_bytes());
        curve.extend_from_slice(&0u16.to_be_bytes());
        curve.extend_from_slice(b"parf");
        curve.extend_from_slice(&[0u8; 4]);
        curve.extend_from_slice(&0u16.to_be_bytes());
        curve.extend_from_slice(&0u16.to_be_bytes());
        for value in [1.0f32, 1.0, 0.0, 0.0] {
            curve.extend_from_slice(&value.to_be_bytes());
        }
        curve
    }

    /// An mpet tag with a curve-set element and a float CLUT whose first
    /// output is L* (0..100) following the most significant input.
    fn mpet_tag_rgb(grid: usize) -> Vec<u8> {
        let curves: Vec<Vec<u8>> = (0..3).map(|_| mpet_curve_identity()).collect();
        let mut cvst = Vec::new();
        cvst.extend_from_slice(b"cvst");
        cvst.extend_from_slice(&[0u8; 4]);
        cvst.extend_from_slice(&3u16.to_be_bytes());
        cvst.extend_from_slice(&3u16.to_be_bytes());
        let table = 12 + curves.len() * 8;
        let mut curve_offset = table as u32;
        for curve in &curves {
            cvst.extend_from_slice(&curve_offset.to_be_bytes());
            cvst.extend_from_slice(&(curve.len() as u32).to_be_bytes());
            curve_offset += curve.len() as u32;
        }
        for curve in &curves {
            cvst.extend_from_slice(curve);
        }

        let mut clut = Vec::new();
        clut.extend_from_slice(b"clut");
        clut.extend_from_slice(&[0u8; 4]);
        clut.extend_from_slice(&3u16.to_be_bytes());
        clut.extend_from_slice(&3u16.to_be_bytes());
        let mut dims = [0u8; 16];
        for dim in dims.iter_mut().take(3) {
            *dim = grid as u8;
        }
        clut.extend_from_slice(&dims);
        for cell in 0..cells(grid, 3) {
            let first = cell / (grid * grid);
            let level = 100.0 * first as f32 / (grid - 1) as f32;
            clut.extend_from_slice(&level.to_be_bytes());
            clut.extend_from_slice(&0.0f32.to_be_bytes());
            clut.extend_from_slice(&0.0f32.to_be_bytes());
        }

        let mut tag = vec![0u8; 16 + 2 * 8];
        tag[0..4].copy_from_slice(b"mpet");
        tag[8..10].copy_from_slice(&3u16.to_be_bytes());
        tag[10..12].copy_from_slice(&3u16.to_be_bytes());
        tag[12..16].copy_from_slice(&2u32.to_be_bytes());
        let elements = [cvst, clut];
        let mut offset = tag.len() as u32;
        for (index, element) in elements.iter().enumerate() {
            let at = 16 + index * 8;
            tag[at..at + 4].copy_from_slice(&offset.to_be_bytes());
            tag[at + 4..at + 8].copy_from_slice(&(element.len() as u32).to_be_bytes());
            offset += element.len() as u32;
        }
        for element in elements {
            tag.extend_from_slice(&element);
        }
        tag
    }

    fn mft2_tag(input: usize, output: usize, grid: usize, clut: &[u16]) -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend_from_slice(b"mft2");
        tag.extend_from_slice(&[0u8; 4]);
        tag.push(input as u8);
        tag.push(output as u8);
        tag.push(grid as u8);
        tag.push(0);
        for index in 0..9 {
            let value = if index % 4 == 0 { 1.0 } else { 0.0 };
            tag.extend_from_slice(&fixed(value));
        }
        tag.extend_from_slice(&256u16.to_be_bytes());
        tag.extend_from_slice(&256u16.to_be_bytes());
        for _ in 0..input {
            for value in 0..256u16 {
                tag.extend_from_slice(&(value * 257).to_be_bytes());
            }
        }
        for value in clut {
            tag.extend_from_slice(&value.to_be_bytes());
        }
        for _ in 0..output {
            for value in 0..256u16 {
                tag.extend_from_slice(&(value * 257).to_be_bytes());
            }
        }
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

    fn v4_profile() -> Vec<u8> {
        let clut = clut_rgb_u8(2);
        let mut clut1 = Vec::new();
        for _ in 0..cells(2, 3) {
            clut1.extend_from_slice(&[128, 128, 128]);
        }
        build_profile(
            0x0430_0000,
            b"mntr",
            b"Lab ",
            &[
                (b"wtpt", xyz_tag([0.9505, 1.0, 1.089])),
                (b"bkpt", xyz_tag([0.05, 0.05, 0.05])),
                (b"A2B0", mft1_tag(3, 3, 2, &clut)),
                (b"A2B1", mft1_tag(3, 3, 2, &clut1)),
                (b"B2A0", mft1_tag(3, 3, 2, &clut)),
            ],
        )
    }

    fn v2_profile() -> Vec<u8> {
        build_profile(
            0x0210_0000,
            b"mntr",
            b"Lab ",
            &[
                (b"wtpt", xyz_tag([0.9505, 1.0, 1.089])),
                (b"A2B0", mft1_tag(3, 3, 2, &clut_rgb_u8(2))),
            ],
        )
    }

    fn mab_profile() -> Vec<u8> {
        build_profile(
            0x0430_0000,
            b"mntr",
            b"Lab ",
            &[
                (b"wtpt", xyz_tag([0.9642, 1.0, 0.8249])),
                (b"A2B0", mab_tag_rgb(2, &[0, 65535])),
            ],
        )
    }

    fn mpet_profile() -> Vec<u8> {
        build_profile(
            0x0430_0000,
            b"mntr",
            b"Lab ",
            &[
                (b"wtpt", xyz_tag([0.9642, 1.0, 0.8249])),
                (b"D2B0", mpet_tag_rgb(2)),
            ],
        )
    }

    fn mft2_profile() -> Vec<u8> {
        let mut clut = Vec::new();
        for cell in 0..cells(2, 3) {
            let scale = (cell / 4) as f32;
            clut.push((0.9642 * scale * 32768.0).round() as u16);
            clut.push((scale * 32768.0).round() as u16);
            clut.push((0.8249 * scale * 32768.0).round() as u16);
        }
        build_profile(
            0x0430_0000,
            b"mntr",
            b"XYZ ",
            &[
                (b"wtpt", xyz_tag([0.9642, 1.0, 0.8249])),
                (b"A2B0", mft2_tag(3, 3, 2, &clut)),
            ],
        )
    }

    #[test]
    fn rgb_mft1_a2b_decodes_v2_lab() {
        // Reference: lcms 2.17 _cmsReadInputLUT + cmsPipelineEvalFloat on this
        // exact profile (L* in normal Lab units, a/b +-128):
        //   0 -> 0.00000000, 128/255 -> 50.19608140, 1 -> 100.00000000
        let transform = RgbLutTransform::parse(&v2_profile()).expect("parse v2");
        assert!(transform.has_forward() && !transform.has_reverse());
        approx(
            transform
                .to_pcs_with_policy([0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [0.0; 3],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [50.196_081, 0.0, 0.0],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [100.0, 0.0, 0.0],
            0.01,
        );
        // lcms srgb output for 128/255 is 0.46826345 -> 119.
        assert_eq!(transform.apply([128, 0, 0]), [119, 119, 119]);
    }

    #[test]
    fn rgb_intent_selects_a2b_table() {
        let transform = RgbLutTransform::parse(&v4_profile()).expect("parse v4");
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [100.0, 0.0, 0.0],
            0.01,
        );
        // A2B1 is the constant mid-grey table (lcms: 50.19608140).
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0], 1, Bpc::Off)
                .unwrap(),
            [50.196_081, 0.0, 0.0],
            0.01,
        );
    }

    #[test]
    fn rgb_mab_a2b_uses_v4_lab() {
        // lcms raw pipeline: 0 -> [0, -128, -128], 128/255 -> [50.1960814,
        // -128, -128], 1 -> [100, -128, -128].
        let transform = RgbLutTransform::parse(&mab_profile()).expect("parse mAB");
        approx(
            transform
                .to_pcs_with_policy([0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [0.0, -128.0, -128.0],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [50.196_081, -128.0, -128.0],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [100.0, -128.0, -128.0],
            0.01,
        );
    }

    #[test]
    fn rgb_mpet_d2b0_pipeline_matches_lcms() {
        // DToB0 is an mpet float CLUT (precision is implicit: float32).  lcms
        // raw pipeline for this profile: 0 -> L*=0, 128/255 -> L*=50.19608140,
        // 1 -> L*=100, a/b ~ 0 (tests/../tmp profile, evalin_ref).
        let transform = RgbLutTransform::parse(&mpet_profile()).expect("parse mpet");
        assert!(transform.has_forward());
        approx(
            transform
                .to_pcs_with_policy([0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [0.0; 3],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [50.196_081, 0.0, 0.0],
            0.05,
        );
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [100.0, 0.0, 0.0],
            0.01,
        );
        // lcms prefers the DToB0 float tag over any A2B table (cmsio1.c:341).
        // No DToB1/A2B1 exists, so other intents have no forward table.
        assert!(transform
            .to_pcs_with_policy([128, 0, 0], 1, Bpc::Off)
            .is_none());
    }

    #[test]
    fn rgb_mft2_xyz_matches_lcms() {
        // lcms XYZ output at 128/255: 0.48400879 0.50198367 0.41406250.
        let transform = RgbLutTransform::parse(&mft2_profile()).expect("parse mft2");
        let xyz = crate::icc::lab_d50_to_xyz(
            transform
                .to_pcs_with_policy([128, 0, 0], 1, Bpc::Off)
                .unwrap(),
        );
        approx(xyz, [0.484_008_8, 0.501_983_7, 0.414_062_5], 1.0e-3);
        // The lut16Type Lab/PCS path is not used here, but the RGB decode must
        // still produce the D50 white at the top grid point.
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0], 1, Bpc::Off)
                .unwrap(),
            [100.0, 0.0, 0.0],
            0.05,
        );
    }

    #[test]
    fn rgb_absolute_intent_scales_by_media_white() {
        // v4 mntr keeps its D65 wtpt, so lcms absolute intent scales the PCS
        // by D65/D50.  lcms: Lab4 output at 128/255, intent 3, is
        //   50.19608140 -1.35777357 -11.07153434
        // and sRGB is 0.42855981 0.47308078 0.54165620.
        let transform = RgbLutTransform::parse(&v4_profile()).expect("parse v4");
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [50.196_081, 0.0, 0.0],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0], 3, Bpc::Off)
                .unwrap(),
            [50.196_081, -1.357_774, -11.071_534],
            0.01,
        );
        assert_eq!(transform.apply_with_intent([128, 0, 0], 3), [109, 121, 138]);
    }

    #[test]
    fn rgb_v2_display_white_is_forced_to_d50() {
        // lcms _cmsReadMediaWhitePoint forces D50 for v2 display profiles
        // (cmsio1.c:77-85), so absolute == relative even though wtpt is D65.
        let transform = RgbLutTransform::parse(&v2_profile()).expect("parse v2");
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0], 3, Bpc::Off)
                .unwrap(),
            transform
                .to_pcs_with_policy([128, 0, 0], 1, Bpc::Off)
                .unwrap(),
            1.0e-3,
        );
    }

    #[test]
    fn rgb_b2a_reverse_decodes_from_pcs() {
        let transform = RgbLutTransform::parse(&v4_profile()).expect("parse v4");
        assert!(transform.has_reverse());
        // L* 50.196 encodes to the mid grid point of the 2x2x2 CLUT, whose
        // first channel is 128 and the other two are constant 128.
        assert_eq!(
            transform.from_pcs_with_policy([50.196_081, 0.0, 0.0], 0, Bpc::Off),
            Some([128, 128, 128])
        );
        assert_eq!(
            transform.from_pcs_with_policy([0.0, 0.0, 0.0], 0, Bpc::Off),
            Some([0, 128, 128])
        );
    }

    #[test]
    fn rgb_f32_path_skips_eight_bit_quantisation() {
        let transform = RgbLutTransform::parse(&v2_profile()).expect("parse v2");
        let byte_lab = transform
            .to_pcs_with_policy([255, 0, 0], 0, Bpc::Off)
            .unwrap();
        let float_lab = transform.to_pcs_f32(&[1.0, 0.0, 0.0], 0).unwrap();
        approx(float_lab, byte_lab, 1.0e-4);
        assert_eq!(transform.apply_f32(&[1.0, 0.0, 0.0], 0), [255, 255, 255]);
        // 0.25 lies between the two nearest 8-bit levels (63/255, 64/255).
        let quarter = transform.to_pcs_f32(&[0.25, 0.0, 0.0], 0).unwrap()[0];
        let low = transform
            .to_pcs_with_policy([63, 0, 0], 0, Bpc::Off)
            .unwrap()[0];
        let high = transform
            .to_pcs_with_policy([64, 0, 0], 0, Bpc::Off)
            .unwrap()[0];
        assert!(
            quarter > low && quarter < high,
            "{quarter} not in ({low}, {high})"
        );
    }

    #[test]
    fn bpc_maps_source_black_to_destination_black() {
        // lcms ComputeBlackPointCompensation fixes D50 and maps bpin -> bpout
        // (cmscnvrt.c:169-199).
        let black_in = [0.05, 0.05, 0.05];
        let to_black = xyz_d50_to_lab([0.05, 0.05, 0.05]);
        approx(
            compensate_black(to_black, black_in, [0.0; 3]),
            [0.0; 3],
            1.0e-3,
        );
        approx(
            compensate_black([100.0, 0.0, 0.0], black_in, [0.0; 3]),
            [100.0, 0.0, 0.0],
            1.0e-3,
        );
        // The same black point on both sides is an exact identity.
        approx(
            compensate_black([50.196_081, 0.0, 0.0], black_in, black_in),
            [50.196_081, 0.0, 0.0],
            1.0e-3,
        );
    }

    #[test]
    fn bpc_intermediate_matches_lcms_formula() {
        // a = (bpout - D50) / (bpin - D50), b = -D50 (bpout-bpin)/(bpin-D50)
        // applied in XYZ; for Lab(50.196,0,0) the result is
        // 44.65760 -1.02684 2.41617 (computed with the formula at
        // cmscnvrt.c:183-198).
        let compensated = compensate_black([50.196_081, 0.0, 0.0], [0.05, 0.05, 0.05], [0.0; 3]);
        approx(compensated, [44.657_6, -1.026_84, 2.416_17], 0.02);
    }

    #[test]
    fn relative_bpc_matches_lcms_for_rgb_lut_profile() {
        // lcms 2.19, RGB_8 -> Lab4, INTENT_RELATIVE_COLORIMETRIC:
        //   no BPC: black 10.91935635 0.01946253 -0.00778961
        //   BPC:    black -0.00000040 0.00000757 0.00000757
        //           mix    41.52204990 -4.57345742 -33.49189687
        // srgb_lab_pcs.icc is a v4 mAB/mBA profile with no bkpt tag, so the
        // source black point comes from the A2B1 darker colorant
        // (cmssamp.c:64-147).
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../refs/engines/pdfium/third_party/skia/resources/icc_profiles/srgb_lab_pcs.icc"
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let transform = RgbLutTransform::parse(&data).expect("parse srgb_lab_pcs");
        approx(
            transform
                .pcs_from_f32(&[0.0, 0.0, 0.0], 1, Bpc::Off)
                .unwrap(),
            [10.919_356, 0.019_463, -0.007_790],
            0.05,
        );
        approx(
            transform
                .pcs_from_f32(&[0.0, 0.0, 0.0], 1, Bpc::On)
                .unwrap(),
            [0.0, 0.0, 0.0],
            0.05,
        );
        approx(
            transform
                .pcs_from_f32(&[51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0], 1, Bpc::On)
                .unwrap(),
            [41.522_050, -4.573_457, -33.491_897],
            0.1,
        );
        // Absolute intent is never compensated (cmscnvrt.c:1136-1137).
        assert_eq!(
            transform.apply_with_options([128, 0, 0], 3, true),
            transform.apply_with_intent([128, 0, 0], 3)
        );
    }
}
