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
