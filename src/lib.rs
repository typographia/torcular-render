//! L3 - the CPU rasteriser over the device-neutral display list.
//!
//! The IR itself lives in torcular-display; this crate keeps the tiny-skia
//! backend, the tile renderer and the image cache, and re-exports the IR so
//! existing callers keep compiling.

pub mod cpu;
pub mod job;

#[allow(unused_imports)]
pub(crate) use torcular_layout::{Point, Rect};

#[cfg(not(target_arch = "wasm32"))]
pub use cpu::render_parallel;
pub use cpu::{
    clear_image_cache, decode_image_pixels, encode_png, image_cache_budget, image_cache_bytes,
    prune_image_cache, render, render_tile, set_image_cache_budget, type_map, with_cancel_handle,
    with_cancel_probe, with_image_cache_disabled, with_image_decode_cap, with_render_deadline,
    write_png, write_png_with_speed, write_png_with_speed_to, BandSchedule, CancelHandle,
    RenderError, Viewport,
};
pub use job::{JobState, RenderJob, RenderOptions, DEFAULT_BANDS};

pub use torcular_display::*;
pub use torcular_display::{cmyk, cmyk_icc, icc};

/// The raster container every page render returns.  Re-exported so adapters
/// can consume a finished pixmap (`Pixmap::take`) instead of copying its
/// bytes through an intermediate buffer.
pub use tiny_skia::Pixmap;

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
    use std::sync::Arc;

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

use torcular_display::{Bpc, ImageData, ImageRasterizer};

/// The CPU rasteriser as an [`ImageRasterizer`]: one implementation of the
/// codec path, shared by page rendering and by image extraction hosts.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuImageRasterizer;

impl ImageRasterizer for CpuImageRasterizer {
    fn decode(&self, image: &ImageData, intent: u8, bpc: Bpc) -> Option<(u32, u32, Vec<u8>)> {
        cpu::decode_image_pixels(image, intent, bpc)
    }
}
