//! The first CPU backend.
//!
//! Paths and colours are real.  Text is deliberately drawn as a translucent
//! box for now: the display list carries the exact glyph origin and bbox, but
//! glyph outlines (embedded TrueType/CFF, Type3 procedures) are the next
//! slice.  The renderer says so in the CLI rather than pretending the boxes
//! are glyphs.


use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tiny_skia::{
    PremultipliedColorU8,
    Color, FillRule, IntSize, LineCap, LineJoin, Mask, Paint, PathBuilder, PathStroker, Pixmap,
    PixmapPaint, PixmapRef, RadialGradient, SpreadMode, Stroke, StrokeDash, Transform,
};
use torcular_layout::{PageBox, Point, Rect};

use crate::{
    Bpc, DisplayList, DrawOp, IccProfile, ImageColorSpace, ImageData, ImageFilter, InkPass,
    PathSegment, ShadingKind,
};

pub use torcular_display::Viewport;

/// Small non-cryptographic hasher for the renderer's hot pointer/key caches.
/// The std SipHash default is measurable next to a tiny glyph or image blit.
#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut value = self.0;
        value ^= value >> 33;
        value = value.wrapping_mul(0xff51_afd7_ed55_8ccd);
        value ^= value >> 33;
        value
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        debug_assert!(bytes.len() < 8);
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.0 = (self.0.rotate_left(8) ^ u64::from(value))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.0 = (self.0.rotate_left(16) ^ u64::from(value))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.0 = (self.0.rotate_left(32) ^ u64::from(value))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;

/// tiny-skia wants its own transform type; the page geometry lives in
/// torcular-display so every backend shares it.
mod api;
mod draw;
mod geometry;
mod image;

pub use api::*;
pub use draw::*;
pub use geometry::*;
pub use image::*;


#[cfg(test)]
mod tests;
#[cfg(test)]
mod matte_tests;
#[cfg(test)]
mod jpx_cmyk_tests;
