//! Four-channel ICC transforms (CMYK device profiles).
//!
//! A CMYK profile maps device channels to the PCS with an A2B tag and back
//! with a B2A tag.  The tag parsing and interpolation live in
//! [crate::icc::lut]; this module selects the tag for a rendering intent,
//! applies the lcms white-point rule for the absolute intent and the black
//! point compensation used by cmsFLAGS_BLACKPOINTCOMPENSATION.

use crate::icc::lut::{
    absolute_to_relative, compensate_black, detect_black_points, detect_destination_black_points,
    forward_lut, is_absolute, media_white_point, parse_lut, quantize, read_u32,
    relative_to_absolute, reverse_lut, DeviceKind, Lut,
};
use crate::icc::{lab_d50_to_srgb_f32, srgb_bytes};
use crate::{Bpc, SRGB_TARGET_VERSION};

/// The RGB LUT transform lives in its own module; re-exported here so the
/// existing cmyk_icc::RgbLutTransform path keeps working.
pub use crate::icc::rgb_lut::RgbLutTransform;

/// A parsed CMYK profile: A2B tables (device -> PCS), B2A tables
/// (PCS -> device) and the float mpet tables (DToB/BToD).
#[derive(Clone, Debug, PartialEq)]
pub struct CmykIccTransform {
    a2b: [Option<Lut>; 3],
    b2a: [Option<Lut>; 3],
    /// DToB0..DToB3 / BToD0..BToD3: lcms prefers these over the integer
    /// tables when present (cmsio1.c:341-347).  The mpet float CLUT is
    /// supported.  ICC.1 10.10 only defines 1- and 2-byte CLUT precision for
    /// lutAtoBType; lcms aborts the whole tag read for anything else
    /// (cmstypes.c:2641-2666), and this parser rejects the tag the same way
    /// rather than reinterpreting its bytes.
    a2b_float: [Option<Lut>; 4],
    b2a_float: [Option<Lut>; 4],
    /// Media white point from wtpt, after the lcms display-profile fix.
    white: [f32; 3],
    /// Detected source black point (D50 XYZ) for intents 0/1/2, as
    /// cmsDetectBlackPoint computes it; the bkpt tag is not used by lcms'
    /// default build.
    black: [[f32; 3]; 3],
    /// Destination black point (D50 XYZ) for intents 0/1/2, as
    /// cmsDetectDestinationBlackPoint computes it.  lcms uses the source
    /// detector for the first profile in a link and this one for the last
    /// (cmscnvrt.c:391-392).
    dest_black: [[f32; 3]; 3],
    /// Encoded ICC version (byte 8 of the header).  lcms forces BPC for a v4
    /// profile under the perceptual/saturation intent (cmscnvrt.c:1119-1135).
    version: u32,
}

impl CmykIccTransform {
    /// Parses a CMYK profile.  A non-CMYK colour space, a PCS other than
    /// Lab/XYZ, or a profile with no A2B/B2A table returns None.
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
            // A lut-based output table with a Lab PCS is evaluated with
            // trilinear interpolation in lcms (cmsio1.c:620-624).
            if !forward && pcs_lab && !lut.pcs_float {
                lut.use_trilinear_clut();
            }
            let channels_ok = if forward {
                lut.input_channels == 4 && lut.output_channels == 3
            } else {
                lut.input_channels == 3 && lut.output_channels == 4
            };
            if !channels_ok {
                continue;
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
            DeviceKind::Cmyk,
            version,
            class,
            &a2b,
            &a2b_float,
            &b2a,
            &b2a_float,
        );
        let dest_black = detect_destination_black_points(
            DeviceKind::Cmyk,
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

    /// Device CMYK -> sRGB using intent 0 (perceptual) and the Bpc default
    /// policy.
    pub fn apply(&self, cmyk: [u8; 4]) -> [u8; 3] {
        self.apply_with_intent(cmyk, 0)
    }

    /// Device CMYK -> sRGB using the selected rendering intent and the Bpc
    /// default policy (a v4 profile under perceptual/saturation compensates,
    /// matching lcms with flags=0).
    pub fn apply_with_intent(&self, cmyk: [u8; 4], intent: u8) -> [u8; 3] {
        self.apply_with_policy(cmyk, intent, Bpc::Default)
    }

    /// Device CMYK -> sRGB with an explicit black point compensation flag.
    /// true is Bpc::On (unconditional), false is Bpc::Off, which suppresses
    /// even the v4 perceptual force.
    ///
    /// BPC follows cmsFLAGS_BLACKPOINTCOMPENSATION: the source black point
    /// (detected with cmsDetectBlackPoint, not read from bkpt) is mapped onto
    /// the destination black point (zero for our sRGB/D50 output) with the
    /// linear XYZ scaling of lcms ComputeBlackPointCompensation
    /// (cmscnvrt.c:169-199).  lcms only applies it to non-absolute intents
    /// (cmscnvrt.c:386-399).
    pub fn apply_with_options(&self, cmyk: [u8; 4], intent: u8, bpc: bool) -> [u8; 3] {
        self.apply_with_policy(cmyk, intent, Bpc::from_flag(bpc))
    }

    /// Device CMYK -> sRGB under a Bpc policy.
    pub fn apply_with_policy(&self, cmyk: [u8; 4], intent: u8, bpc: Bpc) -> [u8; 3] {
        let input = [
            f32::from(cmyk[0]) / 255.0,
            f32::from(cmyk[1]) / 255.0,
            f32::from(cmyk[2]) / 255.0,
            f32::from(cmyk[3]) / 255.0,
        ];
        match self.pcs_with_policy(&input, intent, bpc) {
            Some(lab) => srgb_bytes(lab_d50_to_srgb_f32(lab)),
            // No forward (A2B) table: fall back to the device formula rather
            // than painting the image black.
            None => crate::cmyk::to_rgb(cmyk[0], cmyk[1], cmyk[2], cmyk[3]),
        }
    }

    /// Device CMYK -> PCS Lab (L 0..100, a/b -128..127) under the Bpc
    /// default policy.
    pub fn to_pcs(&self, cmyk: [u8; 4], intent: u8) -> Option<[f32; 3]> {
        self.to_pcs_with_policy(cmyk, intent, Bpc::Default)
    }

    /// Device CMYK -> PCS Lab under a Bpc policy.
    pub fn to_pcs_with_policy(&self, cmyk: [u8; 4], intent: u8, bpc: Bpc) -> Option<[f32; 3]> {
        let input = [
            f32::from(cmyk[0]) / 255.0,
            f32::from(cmyk[1]) / 255.0,
            f32::from(cmyk[2]) / 255.0,
            f32::from(cmyk[3]) / 255.0,
        ];
        self.to_pcs_f32_with_policy(&input, intent, bpc)
    }

    /// Device CMYK (channels normalised to 0..1) -> PCS Lab, without
    /// quantising to 8 bits first.  Extra input entries are ignored.  Uses
    /// the Bpc default policy.
    pub fn to_pcs_f32(&self, cmyk: &[f32], intent: u8) -> Option<[f32; 3]> {
        self.to_pcs_f32_with_policy(cmyk, intent, Bpc::Default)
    }

    /// Float-input counterpart of [to_pcs_with_policy].
    pub fn to_pcs_f32_with_policy(&self, cmyk: &[f32], intent: u8, bpc: Bpc) -> Option<[f32; 3]> {
        self.pcs_with_policy(cmyk, intent, bpc)
    }

    /// The PCS pipeline behind [to_pcs_f32] and [apply_with_policy]: decode
    /// the A2B output, apply the absolute white-point layer, then the optional
    /// black-point compensation.
    fn pcs_with_policy(&self, cmyk: &[f32], intent: u8, bpc: Bpc) -> Option<[f32; 3]> {
        if cmyk.len() < 4 {
            return None;
        }
        let lut = self.forward_lut(intent)?;
        let lab = lut.decode_pcs(&lut.eval(&cmyk[..4]))?;
        Some(if is_absolute(intent) {
            absolute_to_relative(lab, self.white)
        } else if bpc.enabled(SRGB_TARGET_VERSION, intent) {
            // This half of the pipeline ends at pdfium's v4 sRGB target, so
            // the default policy keys on that version, not on this profile's.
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

    /// Device CMYK (channels normalised to 0..1) -> sRGB bytes under the Bpc
    /// default policy.
    pub fn apply_f32(&self, cmyk: &[f32], intent: u8) -> [u8; 3] {
        self.apply_f32_with_policy(cmyk, intent, Bpc::Default)
    }

    /// Float-input counterpart of [apply_with_options](Self::apply_with_options):
    /// keeps 16-bit samples out of the 8-bit round trip while applying the
    /// same absolute-intent and black-point rules.
    pub fn apply_f32_with_options(&self, cmyk: &[f32], intent: u8, bpc: bool) -> [u8; 3] {
        self.apply_f32_with_policy(cmyk, intent, Bpc::from_flag(bpc))
    }

    /// Float-input counterpart of [apply_with_policy].
    pub fn apply_f32_with_policy(&self, cmyk: &[f32], intent: u8, bpc: Bpc) -> [u8; 3] {
        match self.pcs_with_policy(cmyk, intent, bpc) {
            Some(lab) => srgb_bytes(lab_d50_to_srgb_f32(lab)),
            None => {
                let values = [
                    cmyk.first().copied().unwrap_or(0.0),
                    cmyk.get(1).copied().unwrap_or(0.0),
                    cmyk.get(2).copied().unwrap_or(0.0),
                    cmyk.get(3).copied().unwrap_or(0.0),
                ];
                let bytes = values.map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8);
                crate::cmyk::to_rgb(bytes[0], bytes[1], bytes[2], bytes[3])
            }
        }
    }

    /// PCS Lab -> device CMYK.  None when the profile has no B2A table.
    /// Uses the Bpc default policy.
    pub fn from_pcs(&self, lab: [f32; 3], intent: u8) -> Option<[u8; 4]> {
        self.from_pcs_with_policy(lab, intent, Bpc::Default)
    }

    /// PCS Lab -> device CMYK with an explicit black point compensation flag.
    /// The source is the D50 PCS, so its black point is zero; the destination
    /// is this profile.
    pub fn from_pcs_with_options(&self, lab: [f32; 3], intent: u8, bpc: bool) -> Option<[u8; 4]> {
        self.from_pcs_with_policy(lab, intent, Bpc::from_flag(bpc))
    }

    /// PCS Lab -> device CMYK under a Bpc policy.
    pub fn from_pcs_with_policy(&self, lab: [f32; 3], intent: u8, bpc: Bpc) -> Option<[u8; 4]> {
        Some(self.from_pcs_f32_with_policy(lab, intent, bpc)?.map(quantize))
    }

    /// Float-output counterpart of [from_pcs_with_policy]: the B2A table's
    /// output stays off the 8-bit grid, so a >8-bit image can link through
    /// the PCS in f32.  This profile is the conversion target, so
    /// [Bpc::Default] keys on its own version (cmscnvrt.c:610-618).
    pub fn from_pcs_f32_with_policy(
        &self,
        lab: [f32; 3],
        intent: u8,
        bpc: Bpc,
    ) -> Option<[f32; 4]> {
        let lut = self.reverse_lut(intent)?;
        let lab = if is_absolute(intent) {
            relative_to_absolute(lab, self.white)
        } else if bpc.enabled(self.version, intent) {
            compensate_black(lab, [0.0; 3], self.dest_black_for(intent))
        } else {
            lab
        };
        let input = lut.encode_pcs(lab);
        let output = lut.eval(&input);
        if output.len() < 4 {
            return None;
        }
        Some([output[0], output[1], output[2], output[3]])
    }

    /// Links source device CMYK through the PCS into a destination device
    /// CMYK: source A2B -> PCS -> destination B2A.  Uses the Bpc default
    /// policy.
    pub fn link(source: &Self, dest: &Self, cmyk: [u8; 4], intent: u8) -> Option<[u8; 4]> {
        Self::link_with_policy(source, dest, cmyk, intent, Bpc::Default)
    }

    /// [link](Self::link) with an explicit black point compensation flag.
    ///
    /// BPC maps the source profile's black point onto the destination's
    /// before the reverse table runs, and lcms only applies it to
    /// non-absolute intents (cmscnvrt.c:386-399); an absolute intent keeps
    /// the media-relative scaling the two conversions already do.
    pub fn link_with_options(
        source: &Self,
        dest: &Self,
        cmyk: [u8; 4],
        intent: u8,
        bpc: bool,
    ) -> Option<[u8; 4]> {
        Self::link_with_policy(source, dest, cmyk, intent, Bpc::from_flag(bpc))
    }

    /// [link](Self::link) under a Bpc policy.  lcms resolves the default flag
    /// from the conversion's output profile (cmscnvrt.c:610-618), so the
    /// destination's version decides, not the source's: a v4 destination
    /// compensates even when the source is v2.
    pub fn link_with_policy(
        source: &Self,
        dest: &Self,
        cmyk: [u8; 4],
        intent: u8,
        bpc: Bpc,
    ) -> Option<[u8; 4]> {
        let input = [
            f32::from(cmyk[0]) / 255.0,
            f32::from(cmyk[1]) / 255.0,
            f32::from(cmyk[2]) / 255.0,
            f32::from(cmyk[3]) / 255.0,
        ];
        Some(Self::link_f32_with_policy(source, dest, &input, intent, bpc)?.map(quantize))
    }

    /// Float-input/output counterpart of [link_with_policy]: source A2B to
    /// PCS, the optional black-point layer, then the destination B2A, all in
    /// f32.  A >8-bit CMYK image uses this so the PCS link does not quantise
    /// the tints before the destination table runs.
    pub fn link_f32_with_policy(
        source: &Self,
        dest: &Self,
        cmyk: &[f32],
        intent: u8,
        bpc: Bpc,
    ) -> Option<[f32; 4]> {
        let lab = source.to_pcs_f32_with_policy(cmyk, intent, Bpc::Off)?;
        let lab = if bpc.enabled(dest.version, intent) {
            compensate_black(lab, source.black_for(intent), dest.dest_black_for(intent))
        } else {
            lab
        };
        dest.from_pcs_f32_with_policy(lab, intent, Bpc::Off)
    }

    /// Whether the profile has any usable B2A table (PCS -> device), i.e.
    /// whether [from_pcs](Self::from_pcs) and [link](Self::link) can run.
    pub fn has_reverse(&self) -> bool {
        self.b2a.iter().any(Option::is_some) || self.b2a_float.iter().any(Option::is_some)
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

    fn mab_tag(input: usize, output: usize, grid: usize, levels: &[u16], precision: u8) -> Vec<u8> {
        let mut curves_a = Vec::new();
        for _ in 0..input {
            curves_a.extend_from_slice(&para_identity());
        }
        let mut clut = vec![0u8; 20];
        for channel in 0..input {
            clut[channel] = grid as u8;
        }
        clut[16] = precision;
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
        // lcms 2.19 cmsCreateTransform(profile, TYPE_CMYK_8, sRGB, TYPE_RGB_8,
        // INTENT_PERCEPTUAL, 0).  The v4 sRGB target forces BPC here even
        // though the source is v2 (cmscnvrt.c:610-618, 1119-1135).
        let cases = [
            ([0, 0, 0, 0], [255, 255, 255]),
            ([255, 0, 0, 0], [0, 175, 239]),
            ([0, 255, 0, 0], [236, 20, 141]),
            ([0, 0, 255, 0], [255, 242, 0]),
            ([0, 0, 0, 255], [44, 41, 42]),
            ([128, 64, 32, 16], [124, 158, 185]),
        ];
        for (cmyk, expected) in cases {
            let got = transform.apply(cmyk);
            for channel in 0..3 {
                let delta = i32::from(got[channel]) - i32::from(expected[channel]);
                assert!(delta.abs() <= 6, "{cmyk:?} -> {got:?}, lcms {expected:?}");
            }
        }
        let lab = transform
            .to_pcs_with_policy([0, 0, 0, 0], 0, Bpc::Off)
            .expect("to_pcs");
        let device = transform
            .from_pcs_with_policy(lab, 0, Bpc::Off)
            .expect("from_pcs");
        assert!(device.iter().all(|value| *value <= 20), "{device:?}");
    }

    #[test]
    fn mft1_a2b_interpolates_and_decodes_v2_lab() {
        let clut = clut_ch0_u8(4, 3, 2, &[0, 255]);
        let tag = mft1_tag(4, 3, 2, &clut);
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &[(b"A2B0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mft1");
        approx(
            transform
                .to_pcs_with_policy([0, 0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [50.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([255, 255, 255, 255], 0, Bpc::Off)
                .unwrap(),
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
            transform.from_pcs_with_policy([50.0, 0.0, 0.0], 0, Bpc::Off),
            Some([64, 128, 192, 255])
        );
    }

    #[test]
    fn mab_a2b_uses_v4_lab() {
        let tag = mab_tag(4, 3, 2, &[0, 65535], 2);
        let profile = build_profile(0x0430_0000, b"CMYK", b"Lab ", &[(b"A2B0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mAB");
        approx(
            transform
                .to_pcs_with_policy([0, 0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [50.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([255, 0, 0, 0], 0, Bpc::Off)
                .unwrap(),
            [100.0, 0.0, 0.0],
            0.6,
        );
    }

    #[test]
    fn mba_b2a_uses_v4_lab() {
        let tag = mba_tag(3, 4, 3, &[0, 32768, 65535]);
        let profile = build_profile(0x0430_0000, b"CMYK", b"Lab ", &[(b"B2A0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse mBA");
        let black = transform
            .from_pcs_with_policy([0.0, 0.0, 0.0], 0, Bpc::Off)
            .unwrap();
        assert!(black.iter().all(|value| *value <= 2), "{black:?}");
        assert_eq!(
            transform.from_pcs_with_policy([50.0, 0.0, 0.0], 0, Bpc::Off),
            Some([128, 128, 128, 128])
        );
        let white = transform
            .from_pcs_with_policy([100.0, 0.0, 0.0], 0, Bpc::Off)
            .unwrap();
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
            transform
                .to_pcs_with_policy([10, 20, 30, 40], 0, Bpc::Off)
                .unwrap(),
            [0.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([10, 20, 30, 40], 1, Bpc::Off)
                .unwrap(),
            [50.196, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([10, 20, 30, 40], 2, Bpc::Off)
                .unwrap(),
            [100.0, 0.0, 0.0],
            0.6,
        );
        approx(
            transform
                .to_pcs_with_policy([10, 20, 30, 40], 3, Bpc::Off)
                .unwrap(),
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
            sparse
                .to_pcs_with_policy([0, 0, 0, 0], 1, Bpc::Off)
                .unwrap(),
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
        assert_eq!(
            source.from_pcs_with_policy([50.0, 0.0, 0.0], 0, Bpc::Off),
            None
        );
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
        let lab = transform
            .to_pcs_with_policy([0, 0, 0, 0], 0, Bpc::Off)
            .unwrap();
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
            let lab = transform.to_pcs_with_policy(cmyk, 0, Bpc::Off).unwrap();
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
            let device = transform
                .from_pcs_with_policy(lab, 0, Bpc::Off)
                .expect("from_pcs");
            for channel in 0..4 {
                let delta = i32::from(device[channel]) - i32::from(expected[channel]);
                assert!(
                    delta.abs() <= 4,
                    "Lab {lab:?} -> {device:?}, lcms {expected:?}"
                );
            }
        }
    }

    #[test]
    fn reverse_only_profile_falls_back_to_device_formula() {
        let tag = mft1_tag(3, 4, 2, &clut_constant_u8(4, 2, 3, [0, 0, 0, 0]));
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &[(b"B2A0", tag)]);
        let transform = CmykIccTransform::parse(&profile).expect("parse reverse only");
        assert!(transform.has_reverse());
        assert!(transform
            .to_pcs_with_policy([10, 20, 30, 40], 0, Bpc::Off)
            .is_none());
        assert_eq!(
            transform.apply([10, 20, 30, 40]),
            crate::cmyk::to_rgb(10, 20, 30, 40)
        );
        assert_eq!(
            transform.apply_with_intent([1, 2, 3, 4], 2),
            crate::cmyk::to_rgb(1, 2, 3, 4)
        );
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

    #[test]
    fn absolute_intent_uses_media_white_point() {
        // Ghostscript default_cmyk is a v2 printer profile whose wtpt is
        // 0.708405 0.735947 0.571045.  lcms absolute intent (XYZ destination
        // profile, so the layer is mediaWhite/D50) gives:
        //   white  -> 88.73056173 -0.25359082 3.64610952
        //   mid    -> 56.37568831 -6.39647800 -13.05442753
        //   sRGB mid -> 0.44229251 0.54591686 0.61789662
        let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        approx(
            transform
                .to_pcs_with_policy([0, 0, 0, 0], 3, Bpc::Off)
                .unwrap(),
            [88.730_562, -0.253_591, 3.646_110],
            0.01,
        );
        approx(
            transform
                .to_pcs_with_policy([128, 64, 32, 16], 3, Bpc::Off)
                .unwrap(),
            [56.375_688, -6.396_478, -13.054_428],
            0.01,
        );
        assert_eq!(
            transform.apply_with_intent([128, 64, 32, 16], 3),
            [113, 139, 158]
        );
        // Relative colorimetric matches lcms (intent 1 A2B1):
        // 64.16360736 -6.89453247 -17.60546613.
        approx(
            transform
                .to_pcs_with_policy([128, 64, 32, 16], 1, Bpc::Off)
                .unwrap(),
            [64.163_607, -6.894_532, -17.605_466],
            0.01,
        );
    }

    #[test]
    fn f32_path_skips_eight_bit_quantisation() {
        let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        let bytes = [128u8, 64, 32, 16];
        let fractions = bytes.map(|value| f32::from(value) / 255.0);
        approx(
            transform.to_pcs_f32(&fractions, 1).unwrap(),
            transform.to_pcs_with_policy(bytes, 1, Bpc::Off).unwrap(),
            1.0e-5,
        );
        assert_eq!(
            transform.apply_f32(&fractions, 1),
            transform.apply_with_intent(bytes, 1)
        );
        // 0.5 is not an 8-bit level; the float path must not round it first.
        let half = [0.5f32, 0.25, 0.125, 0.0625];
        let rounded = half.map(|value| (value * 255.0).round() as u8);
        assert_ne!(
            transform.to_pcs_f32(&half, 1).unwrap()[0],
            transform.to_pcs_with_policy(rounded, 1, Bpc::Off).unwrap()[0]
        );
        // 16-bit input: 0x8000/65535 differs from 128/255.
        approx(
            transform
                .to_pcs_f32(&[32768.0 / 65535.0, 0.0, 0.0, 0.0], 1)
                .unwrap(),
            transform
                .to_pcs_f32(&[128.0 / 255.0, 0.0, 0.0, 0.0], 1)
                .unwrap(),
            0.3,
        );
    }

    #[test]
    fn bpc_uses_detected_black_point_and_ignores_bkpt() {
        // A2B0 is a constant mid-grey and B2A0 lets the perceptual round trip
        // run.  lcms 2.19 (fork sources, Lab4 destination, relative intent +
        // cmsFLAGS_BLACKPOINTCOMPENSATION) turns that grey into
        //   1.82305947 0.00008357 0.00006837
        // The bkpt tag (0.05) is deliberately not consulted: lcms' default
        // build leaves CMS_USE_PROFILE_BLACK_POINT_TAG off (cmssamp.c:277).
        let a2b = mft1_tag(4, 3, 2, &clut_constant_u8(3, 2, 4, [128, 128, 128, 0]));
        let b2a = mft1_tag(3, 4, 2, &clut_constant_u8(4, 2, 3, [64, 128, 192, 255]));
        let tags = [
            (b"wtpt", xyz_tag([0.9642, 1.0, 0.8249])),
            (b"bkpt", xyz_tag([0.05, 0.05, 0.05])),
            (b"A2B0", a2b),
            (b"B2A0", b2a),
        ];
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &tags);
        let transform = CmykIccTransform::parse(&profile).expect("parse bpc profile");
        let mid_grey = [0.0f32; 4];
        approx(
            transform.pcs_with_policy(&mid_grey, 1, Bpc::Off).unwrap(),
            [50.196_081, 0.0, 0.0],
            0.05,
        );
        approx(
            transform.pcs_with_policy(&mid_grey, 1, Bpc::On).unwrap(),
            [1.823_059, 0.000_084, 0.000_068],
            0.05,
        );
        // Without B2A0 the perceptual round trip cannot run, so lcms leaves
        // the black point at zero and BPC is the identity.
        let tags = [
            (b"wtpt", xyz_tag([0.9642, 1.0, 0.8249])),
            (b"bkpt", xyz_tag([0.05, 0.05, 0.05])),
            (
                b"A2B0",
                mft1_tag(4, 3, 2, &clut_constant_u8(3, 2, 4, [128, 128, 128, 0])),
            ),
        ];
        let profile = build_profile(0x0210_0000, b"CMYK", b"Lab ", &tags);
        let transform = CmykIccTransform::parse(&profile).expect("parse roundtrip-less");
        assert_eq!(
            transform.pcs_with_policy(&mid_grey, 1, Bpc::On).unwrap(),
            transform.pcs_with_policy(&mid_grey, 1, Bpc::Off).unwrap()
        );
        // The explicit Off entry point still suppresses compensation; the
        // default policy no longer does, because this half converts into the
        // v4 sRGB target and lcms forces BPC for the perceptual intent.
        assert_eq!(
            transform.apply_with_options([0, 0, 0, 0], 0, false),
            transform.apply_with_policy([0, 0, 0, 0], 0, Bpc::Off)
        );
        assert_ne!(transform.apply([0, 0, 0, 0]), transform.apply_with_options([0, 0, 0, 0], 0, false));
    }

    #[test]
    fn relative_bpc_matches_lcms_detected_black() {
        // lcms 2.19 CMYK_8 -> Lab4, INTENT_RELATIVE_COLORIMETRIC with
        // cmsFLAGS_BLACKPOINTCOMPENSATION.  default_cmyk is v2, so the source
        // black point is the perceptual round trip of cmssamp.c:151-186.
        let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        let mid = [128.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0, 16.0 / 255.0];
        approx(
            transform.pcs_with_policy(&mid, 1, Bpc::On).unwrap(),
            [62.924_623, -7.283_328, -18.428_616],
            0.05,
        );
        approx(
            transform
                .pcs_with_policy(&[0.0, 0.0, 0.0, 1.0], 1, Bpc::On)
                .unwrap(),
            [12.264_426, 1.995_281, 0.110_475],
            0.05,
        );
    }

    #[test]
    fn xyz_pcs_black_point_matches_lcms_roundtrip() {
        // ps_cmyk.icc has an XYZ PCS and only perceptual tables.  lcms 2.19
        // (fork sources, compiled here) still reports a nonzero source black
        // point for the relative intent because an output profile with an ink
        // colour space uses BlackPointUsingPerceptualBlack (cmssamp.c:313-317):
        //   cmsDetectBlackPoint            intent 1 -> 0.00332503 0.00344849 0.00284466
        //   cmsDetectDestinationBlackPoint intent 1 -> the same point
        // The second line is a fallback, not a fit: B2A1 does not exist, so
        // cmsIsCLUT(..., OUTPUT) is false and the destination point is handled
        // as an input-side profile (cmssamp.c:451-457).  Intents 0 and 2 get
        // the fixed v4 perceptual black.
        //
        // The round trip starts from the Lab4 abstract profile, whose black
        // point is zero, and _cmsLinkProfiles forces BPC for v4 perceptual
        // profiles (cmscnvrt.c:1129-1134), so the XYZ reaching B2A0 is scaled
        // from zero onto 0.00336/0.0034731/0.00287 instead of exactly zero.
        // That lands on the far side of the profile's 254/255 discontinuity,
        // which is what makes the detected point nonzero.
        //
        // The rest of the agreement comes from the 16-bit tables: even with
        // the double Lab format, lcms evaluates every lut16Type curve and
        // CLUT through the fixed-point path (cmsEvalToneCurve16,
        // TetrahedralInterp16 at cmsintrp.c:721), where the 254/255 breakpoint
        // yields 65307 rather than the float 65306.2.  roundtrip_lab replays
        // that through Lut::eval_u16_fixed for an XYZ PCS.
        let Ok(data) = std::fs::read("/usr/share/color/icc/ghostscript/ps_cmyk.icc") else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse ps_cmyk");
        approx(
            transform.black[1],
            [0.003_325_03, 0.003_448_49, 0.002_844_66],
            4.0e-9,
        );
        approx(
            transform.dest_black[1],
            [0.003_325_03, 0.003_448_49, 0.002_844_66],
            4.0e-9,
        );
        approx(
            transform.black[0],
            [0.003_36, 0.003_473_1, 0.002_87],
            1.0e-9,
        );
        assert_eq!(transform.dest_black[0], transform.black[0]);
        assert_eq!(transform.dest_black[2], transform.black[2]);
        // K=100% through relative intent with BPC: lcms gives Lab
        // -3.12578417 (the "K -> L -3.1258" reference).  The black-point
        // round trip above now matches lcms to 1e-6 XYZ; this forward
        // conversion keeps the float path and its 0.05 tolerance.
        approx(
            transform
                .pcs_with_policy(&[0.0, 0.0, 0.0, 1.0], 1, Bpc::On)
                .unwrap(),
            [-3.125_784, -0.000_007_6, -0.000_007_6],
            0.05,
        );
        // Without BPC the A2B0 black is on zero.
        approx(
            transform
                .pcs_with_policy(&[0.0, 0.0, 0.0, 1.0], 1, Bpc::Off)
                .unwrap(),
            [0.0, 0.0, 0.0],
            0.01,
        );
        // The relative A2B0 values still match lcms to 0.01 (see
        // v4_mft2_xyz_profile_matches_lcms).
        let mid = [128.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0, 16.0 / 255.0];
        approx(
            transform.pcs_with_policy(&mid, 1, Bpc::Off).unwrap(),
            [82.706_618, -16.556_282, -14.985_416],
            0.05,
        );
        // Absolute intent never applies BPC (cmscnvrt.c:1136-1137).
        assert_eq!(
            transform.pcs_with_policy(&mid, 3, Bpc::On).unwrap(),
            transform.pcs_with_policy(&mid, 3, Bpc::Off).unwrap()
        );
    }

    #[test]
    fn destination_black_point_matches_lcms_adobe_fit() {
        // lcms 2.19 cmsDetectDestinationBlackPoint on default_cmyk (v2, Lab
        // PCS, all three B2A tables).  The relative intent starts from the
        // source black point and the mid range is straight, so it returns
        // that point unchanged; perceptual and saturation run the Adobe
        // quadratic fit and land at L* 16.14820793.
        //   intent 0: 0.02052407 0.02128611 0.01755891 (Lab 16.14820793 0 0)
        //   intent 1: 0.02120764 0.02199506 0.01814373 (== source point)
        //   intent 2: same as intent 0
        //
        // Both intents come from CreateRoundtripXForm, i.e. the 256-step Lab
        // ramp through B2A(intent) then A2B(relative) with a double Lab
        // connection space.  lcms still evaluates every lut16Type curve and
        // CLUT through the 16-bit code path (`cmsEvalToneCurveFloat` falls
        // back to cmsEvalToneCurve16 for a table curve, cmsgamma.c:1430-1446;
        // EvaluateCLUTfloatIn16 -> TrilinearInterp16, cmsintrp.c:544-609),
        // and brackets the tag with the LabV4ToV2/V2ToV4 matrices
        // (cmsio1.c:375-379, 631-636).  roundtrip_lab replays exactly that
        // through Lut::eval_u16_fixed, so the values agree to float32.
        let Ok(data) = std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc")
        else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        approx(
            transform.dest_black[0],
            [0.020_524_07, 0.021_286_11, 0.017_558_91],
            1.0e-7,
        );
        approx(
            transform.dest_black[1],
            [0.021_207_64, 0.021_995_06, 0.018_143_73],
            1.0e-7,
        );
        assert_eq!(transform.dest_black[2], transform.dest_black[0]);
        assert_eq!(transform.dest_black[1], transform.black[1]);
        // The source detector is unchanged: darker colorant for relative and
        // the perceptual round trip only for the output-class CMYK profile.
        approx(
            transform.black[0],
            [0.013_487_71, 0.013_723_49, 0.011_089_38],
            1.0e-7,
        );
    }

    #[test]
    fn link_black_point_compensation_matches_lcms() {
        // lcms 2.19 CMYK_8 -> CMYK_8 link with INTENT_RELATIVE_COLORIMETRIC,
        // with and without cmsFLAGS_BLACKPOINTCOMPENSATION.  Values are the
        // raw device bytes from the fork build.
        let (Ok(ps), Ok(def)) = (
            std::fs::read("/usr/share/color/icc/ghostscript/ps_cmyk.icc"),
            std::fs::read("/usr/share/ghostscript/10.06.0/iccprofiles/default_cmyk.icc"),
        ) else {
            return;
        };
        let ps = CmykIccTransform::parse(&ps).expect("parse ps_cmyk");
        let def = CmykIccTransform::parse(&def).expect("parse default_cmyk");
        let near = [
            [0u8, 0, 0, 255],
            [0, 0, 0, 254],
            [0, 0, 0, 253],
            [0, 0, 0, 240],
            [255, 255, 255, 255],
            [10, 5, 3, 250],
            [128, 64, 32, 16],
        ];
        let close = |got: [u8; 4], want: [u8; 4]| {
            for channel in 0..4 {
                let delta = i32::from(got[channel]) - i32::from(want[channel]);
                assert!(delta.abs() <= 1, "{got:?} vs lcms {want:?}");
            }
        };
        let ps_to_def_no_bpc = [
            [190, 173, 167, 230],
            [189, 173, 168, 228],
            [188, 173, 169, 228],
            [172, 160, 159, 141],
            [190, 173, 167, 230],
            [196, 167, 167, 224],
            [94, 3, 18, 0],
        ];
        let ps_to_def_bpc = [
            [185, 173, 170, 227],
            [184, 173, 171, 225],
            [181, 172, 171, 213],
            [168, 154, 152, 115],
            [185, 173, 170, 227],
            [187, 164, 167, 186],
            [90, 3, 17, 0],
        ];
        let def_to_ps_no_bpc = [
            [245, 246, 246, 0],
            [245, 246, 246, 0],
            [245, 245, 245, 0],
            [240, 241, 240, 0],
            [251, 252, 252, 0],
            [245, 245, 245, 0],
            [190, 165, 130, 0],
        ];
        let def_to_ps_bpc = [
            [250, 250, 250, 0],
            [250, 250, 250, 0],
            [250, 250, 250, 0],
            [245, 245, 245, 0],
            [255, 255, 255, 0],
            [249, 250, 249, 0],
            [194, 168, 133, 0],
        ];
        for (index, cmyk) in near.into_iter().enumerate() {
            close(
                CmykIccTransform::link_with_options(&ps, &def, cmyk, 1, false).unwrap(),
                ps_to_def_no_bpc[index],
            );
            close(
                CmykIccTransform::link_with_options(&ps, &def, cmyk, 1, true).unwrap(),
                ps_to_def_bpc[index],
            );
            close(
                CmykIccTransform::link_with_options(&def, &ps, cmyk, 1, false).unwrap(),
                def_to_ps_no_bpc[index],
            );
            close(
                CmykIccTransform::link_with_options(&def, &ps, cmyk, 1, true).unwrap(),
                def_to_ps_bpc[index],
            );
        }
    }

    #[test]
    fn a_lut_atob_clut_precision_three_is_rejected() {
        // ICC.1 10.10 defines lutAtoBType CLUT precision as 1 or 2 bytes.
        // lcms aborts the whole tag read for anything else
        // (cmstypes.c:2641-2666); it never reinterprets the payload as
        // 16-bit entries.  We must not either.
        let tag = mab_tag(4, 3, 2, &[0, 65535], 3);
        let profile = build_profile(0x0430_0000, b"CMYK", b"Lab ", &[(b"A2B0", tag)]);
        assert!(CmykIccTransform::parse(&profile).is_none());
        // With a usable B2A table the profile still parses, but the bad A2B
        // tag is absent rather than half-read.
        let b2a = mft1_tag(3, 4, 2, &clut_constant_u8(4, 2, 3, [64, 128, 192, 255]));
        let bad_a2b = mab_tag(4, 3, 2, &[0, 65535], 3);
        let profile = build_profile(
            0x0430_0000,
            b"CMYK",
            b"Lab ",
            &[(b"A2B0", bad_a2b), (b"B2A0", b2a)],
        );
        let transform = CmykIccTransform::parse(&profile).expect("parse reverse-only");
        assert!(transform
            .to_pcs_with_policy([0, 0, 0, 0], 0, Bpc::Off)
            .is_none());
        assert!(transform.has_reverse());
        assert_eq!(
            transform.from_pcs_with_policy([50.0, 0.0, 0.0], 0, Bpc::Off),
            Some([64, 128, 192, 255])
        );
    }

    /// lcms forces BPC for a v4 profile under the perceptual/saturation
    /// intent regardless of cmsFLAGS_BLACKPOINTCOMPENSATION
    /// (cmscnvrt.c:1119-1135), and clears it for absolute; the policy default
    /// has to reproduce that, while an explicit Off still wins.
    #[test]
    fn v4_default_policy_matches_the_lcms_force() {
        let Ok(ps) = std::fs::read("/usr/share/color/icc/ghostscript/ps_cmyk.icc") else {
            return;
        };
        let transform = CmykIccTransform::parse(&ps).expect("parse ps_cmyk");
        let cmyk = [51, 102, 153, 204];
        for intent in [0u8, 2] {
            let default = transform.apply_with_policy(cmyk, intent, Bpc::Default);
            assert_eq!(
                default,
                transform.apply_with_policy(cmyk, intent, Bpc::On),
                "intent {intent} default is the forced BPC"
            );
            assert_ne!(
                default,
                transform.apply_with_policy(cmyk, intent, Bpc::Off),
                "intent {intent} explicit Off disables the v4 force"
            );
        }
        // Relative colorimetric is not forced; the default leaves it off,
        // and absolute always clears it.
        assert_eq!(
            transform.apply_with_policy(cmyk, 1, Bpc::Default),
            transform.apply_with_policy(cmyk, 1, Bpc::Off)
        );
        assert_eq!(
            transform.apply_with_policy(cmyk, 3, Bpc::Default),
            transform.apply_with_policy(cmyk, 3, Bpc::Off)
        );
    }

    #[test]
    fn v2_source_still_forces_the_default_toward_srgb() {
        // The device -> PCS half ends at pdfium's v4 sRGB target, so the
        // default policy is forced for intent 0/2 even for a v2 source
        // (cmscnvrt.c:610-618).  Relative colorimetric stays unforced.
        let Ok(data) = std::fs::read("/usr/share/color/icc/ghostscript/default_cmyk.icc") else {
            return;
        };
        let transform = CmykIccTransform::parse(&data).expect("parse default_cmyk");
        assert!(transform.version < 0x0400_0000, "default_cmyk must be v2");
        let cmyk = [128, 64, 32, 16];
        for intent in [0u8, 2] {
            assert_eq!(
                transform.apply_with_policy(cmyk, intent, Bpc::Default),
                transform.apply_with_policy(cmyk, intent, Bpc::On),
                "intent {intent} default is the forced BPC"
            );
        }
        assert_eq!(
            transform.apply_with_policy(cmyk, 1, Bpc::Default),
            transform.apply_with_policy(cmyk, 1, Bpc::Off)
        );
    }

    #[test]
    fn link_default_policy_uses_the_destination_version() {
        // ps_cmyk.icc is v4 and default_cmyk.icc is v2.  lcms resolves the
        // forced flag from the conversion's output profile
        // (cmscnvrt.c:610-618), so only the link *into* the v4 profile
        // compensates by default.
        let (Ok(ps), Ok(def)) = (
            std::fs::read("/usr/share/color/icc/ghostscript/ps_cmyk.icc"),
            std::fs::read("/usr/share/color/icc/ghostscript/default_cmyk.icc"),
        ) else {
            return;
        };
        let ps = CmykIccTransform::parse(&ps).expect("parse ps_cmyk");
        let def = CmykIccTransform::parse(&def).expect("parse default_cmyk");
        assert!(ps.version >= 0x0400_0000, "ps_cmyk must be v4");
        assert!(def.version < 0x0400_0000, "default_cmyk must be v2");
        let cmyk = [51, 102, 153, 204];
        let into_v4 =
            CmykIccTransform::link_with_policy(&def, &ps, cmyk, 0, Bpc::Default).unwrap();
        assert_eq!(
            into_v4,
            CmykIccTransform::link_with_policy(&def, &ps, cmyk, 0, Bpc::On).unwrap()
        );
        assert_ne!(
            into_v4,
            CmykIccTransform::link_with_policy(&def, &ps, cmyk, 0, Bpc::Off).unwrap()
        );
        let into_v2 =
            CmykIccTransform::link_with_policy(&ps, &def, cmyk, 0, Bpc::Default).unwrap();
        assert_eq!(
            into_v2,
            CmykIccTransform::link_with_policy(&ps, &def, cmyk, 0, Bpc::Off).unwrap()
        );
    }
}
