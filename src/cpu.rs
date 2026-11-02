//! The first CPU backend.
//!
//! Paths and colours are real.  Text is deliberately drawn as a translucent
//! box for now: the display list carries the exact glyph origin and bbox, but
//! glyph outlines (embedded TrueType/CFF, Type3 procedures) are the next
//! slice.  The renderer says so in the CLI rather than pretending the boxes
//! are glyphs.

use std::path::Path;

use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};
use torcular_layout::{PageBox, Point, Rect};

use crate::{DisplayList, DrawOp, PathSegment};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// CropBox left, in points.
    pub x: f32,
    /// CropBox bottom, in points.
    pub y: f32,
    /// CropBox width, in points.
    pub width: f32,
    /// CropBox height, in points.
    pub height: f32,
    /// Device pixels per point.
    pub scale: f32,
}

impl Viewport {
    pub fn from_page_box(page: &PageBox, dpi: f32) -> Self {
        let scale = dpi / 72.0;
        Self {
            x: page.crop.left as f32 / 1_000_000.0,
            y: page.crop.bottom as f32 / 1_000_000.0,
            width: page.crop.width() as f32 / 1_000_000.0,
            height: page.crop.height() as f32 / 1_000_000.0,
            scale,
        }
    }

    pub fn pixel_width(&self) -> u32 {
        (self.width * self.scale).ceil().max(1.0) as u32
    }

    pub fn pixel_height(&self) -> u32 {
        (self.height * self.scale).ceil().max(1.0) as u32
    }

    fn transform(&self) -> Transform {
        Transform::from_row(
            self.scale,
            0.0,
            0.0,
            -self.scale,
            -self.x * self.scale,
            (self.y + self.height) * self.scale,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderError {
    pub message: String,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RenderError {}

pub fn render(list: &DisplayList, viewport: &Viewport) -> Result<Pixmap, RenderError> {
    let width = viewport.pixel_width();
    let height = viewport.pixel_height();
    let mut pixmap = Pixmap::new(width, height).ok_or_else(|| RenderError {
        message: format!("cannot allocate a {width}x{height} pixmap"),
    })?;
    pixmap.fill(Color::WHITE);

    let transform = viewport.transform();
    let mut canvas = pixmap.as_mut();
    for op in &list.ops {
        draw_op(&mut canvas, op, transform)?;
    }
    Ok(pixmap)
}

pub fn write_png(pixmap: &Pixmap, path: &Path) -> Result<(), RenderError> {
    let file = std::fs::File::create(path).map_err(|error| RenderError {
        message: format!("{}: {error}", path.display()),
    })?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, pixmap.width(), pixmap.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|error| RenderError {
        message: format!("{}: {error}", path.display()),
    })?;
    writer
        .write_image_data(pixmap.data())
        .map_err(|error| RenderError {
            message: format!("{}: {error}", path.display()),
        })?;
    Ok(())
}

fn draw_op(
    canvas: &mut tiny_skia::PixmapMut<'_>,
    op: &DrawOp,
    transform: Transform,
) -> Result<(), RenderError> {
    match op {
        DrawOp::Path {
            segments,
            fill,
            stroke,
            width,
            even_odd,
            ..
        } => {
            let path = build_path(segments).ok_or_else(|| RenderError {
                message: "empty or invalid path".to_string(),
            })?;
            if let Some(color) = fill {
                let mut paint = Paint::default();
                paint.set_color(color_from(*color));
                paint.anti_alias = true;
                let rule = if *even_odd {
                    FillRule::EvenOdd
                } else {
                    FillRule::Winding
                };
                canvas.fill_path(&path, &paint, rule, transform, None);
            }
            if let Some(color) = stroke {
                let mut paint = Paint::default();
                paint.set_color(color_from(*color));
                paint.anti_alias = true;
                let stroke = Stroke {
                    width: width.max(0.05),
                    ..Stroke::default()
                };
                canvas.stroke_path(&path, &paint, &stroke, transform, None);
            }
        }
        DrawOp::GlyphRun { bbox, .. } => {
            // Text placeholder: a faint box at the exact layout geometry.
            // It makes a wrong origin or advance visible without pretending
            // to be a glyph.
            let rect = rect_path(*bbox);
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(0, 0, 0, 20));
            paint.anti_alias = true;
            canvas.fill_path(&rect, &paint, FillRule::Winding, transform, None);
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(0, 0, 0, 40));
            let stroke = Stroke {
                width: 0.3,
                ..Stroke::default()
            };
            canvas.stroke_path(&rect, &paint, &stroke, transform, None);
        }
        DrawOp::Image { bbox, .. } => {
            let rect = rect_path(*bbox);
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(220, 220, 220, 255));
            canvas.fill_path(&rect, &paint, FillRule::Winding, transform, None);
        }
        DrawOp::Clip { ops, .. } => {
            // Clipping is not lowered yet; draw the children so the page is
            // still inspectable.
            for child in ops {
                draw_op(canvas, child, transform)?;
            }
        }
    }
    Ok(())
}

fn build_path(segments: &[PathSegment]) -> Option<tiny_skia::Path> {
    let mut builder = PathBuilder::new();
    let mut any = false;
    for segment in segments {
        match segment {
            PathSegment::MoveTo(point) => {
                builder.move_to(points(*point).0, points(*point).1);
                any = true;
            }
            PathSegment::LineTo(point) => {
                builder.line_to(points(*point).0, points(*point).1);
                any = true;
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                builder.cubic_to(
                    points(*control1).0,
                    points(*control1).1,
                    points(*control2).0,
                    points(*control2).1,
                    points(*to).0,
                    points(*to).1,
                );
                any = true;
            }
            PathSegment::Close => builder.close(),
        }
    }
    if any {
        builder.finish()
    } else {
        None
    }
}

fn rect_path(rect: Rect) -> tiny_skia::Path {
    let mut builder = PathBuilder::new();
    let (left, bottom) = points(Point::new(rect.left, rect.bottom));
    let (right, top) = points(Point::new(rect.right, rect.top));
    builder.move_to(left, bottom);
    builder.line_to(right, bottom);
    builder.line_to(right, top);
    builder.line_to(left, top);
    builder.close();
    builder.finish().unwrap_or_else(|| {
        // A zero-sized rect still needs a valid path for the fill call.
        let mut empty = PathBuilder::new();
        empty.move_to(0.0, 0.0);
        empty.line_to(0.0, 0.0);
        empty.finish().expect("a line path is valid")
    })
}

fn points(point: Point) -> (f32, f32) {
    (point.x as f32 / 1_000_000.0, point.y as f32 / 1_000_000.0)
}

fn color_from(rgba: [f32; 4]) -> Color {
    Color::from_rgba(rgba[0], rgba[1], rgba[2], rgba[3]).unwrap_or(Color::BLACK)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PathSegment;
    use torcular_layout::{Point, Rect};

    #[test]
    fn a_filled_rectangle_reaches_the_pixmap() {
        let list = DisplayList {
            ops: vec![DrawOp::Path {
                segments: vec![
                    PathSegment::MoveTo(Point::new(10_000_000, 10_000_000)),
                    PathSegment::LineTo(Point::new(90_000_000, 10_000_000)),
                    PathSegment::LineTo(Point::new(90_000_000, 90_000_000)),
                    PathSegment::LineTo(Point::new(10_000_000, 90_000_000)),
                    PathSegment::Close,
                ],
                bbox: Rect::new(10_000_000, 10_000_000, 90_000_000, 90_000_000),
                fill: Some([1.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 1.0,
                even_odd: false,
            }],
        };
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let offset = (50 * pixmap.width() as usize + 50) * 4;
        assert_eq!(&pixmap.data()[offset..offset + 4], &[255, 0, 0, 255]);
    }
}
