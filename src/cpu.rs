//! The first CPU backend.
//!
//! Paths and colours are real.  Text is deliberately drawn as a translucent
//! box for now: the display list carries the exact glyph origin and bbox, but
//! glyph outlines (embedded TrueType/CFF, Type3 procedures) are the next
//! slice.  The renderer says so in the CLI rather than pretending the boxes
//! are glyphs.

use std::path::Path;

use tiny_skia::{
    Color, FillRule, GradientStop, IntSize, LinearGradient, Mask, Paint, PathBuilder, Pixmap,
    PixmapPaint, RadialGradient, SpreadMode, Stroke, Transform,
};
use torcular_layout::{PageBox, Point, Rect};

use crate::{
    DisplayList, DrawOp, ImageColorSpace, ImageData, ImageFilter, PathSegment, ShadingKind,
};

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
    /// Page `/Rotate` in degrees, normalized to 0, 90, 180 or 270.
    pub rotate: i32,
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
            rotate: page.rotate.rem_euclid(360),
        }
    }

    pub fn pixel_width(&self) -> u32 {
        let width = if self.rotate == 90 || self.rotate == 270 {
            self.height
        } else {
            self.width
        };
        let pixels = width * self.scale;
        let nearest = pixels.round();
        let pixels = if (pixels - nearest).abs() < 1e-3 {
            nearest
        } else {
            pixels.ceil()
        };
        pixels.max(1.0) as u32
    }

    pub fn pixel_height(&self) -> u32 {
        let height = if self.rotate == 90 || self.rotate == 270 {
            self.width
        } else {
            self.height
        };
        let pixels = height * self.scale;
        let nearest = pixels.round();
        let pixels = if (pixels - nearest).abs() < 1e-3 {
            nearest
        } else {
            pixels.ceil()
        };
        pixels.max(1.0) as u32
    }

    fn transform(&self) -> Transform {
        let left = self.x * self.scale;
        let bottom = self.y * self.scale;
        let right = (self.x + self.width) * self.scale;
        let top = (self.y + self.height) * self.scale;
        match self.rotate {
            90 => Transform::from_row(0.0, self.scale, self.scale, 0.0, -bottom, -left),
            180 => Transform::from_row(-self.scale, 0.0, 0.0, self.scale, right, -bottom),
            270 => Transform::from_row(0.0, -self.scale, -self.scale, 0.0, top, right),
            _ => Transform::from_row(self.scale, 0.0, 0.0, -self.scale, -left, top),
        }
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
        draw_op(&mut canvas, op, transform, viewport, None)?;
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
    viewport: &Viewport,
    mask: Option<&Mask>,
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
                canvas.fill_path(&path, &paint, rule, transform, mask);
            }
            if let Some(color) = stroke {
                let mut paint = Paint::default();
                paint.set_color(color_from(*color));
                paint.anti_alias = true;
                let stroke = Stroke {
                    width: width.max(0.05),
                    ..Stroke::default()
                };
                canvas.stroke_path(&path, &paint, &stroke, transform, mask);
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
            canvas.fill_path(&rect, &paint, FillRule::Winding, transform, mask);
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(0, 0, 0, 40));
            let stroke = Stroke {
                width: 0.3,
                ..Stroke::default()
            };
            canvas.stroke_path(&rect, &paint, &stroke, transform, mask);
        }
        DrawOp::Image { bbox, image, alpha } => {
            if let Some(pixmap) = decode_image(image) {
                let left = bbox.left as f32 / 1_000_000.0;
                let right = bbox.right as f32 / 1_000_000.0;
                let top = bbox.top as f32 / 1_000_000.0;
                let bottom = bbox.bottom as f32 / 1_000_000.0;
                let x0 = (left - viewport.x) * viewport.scale;
                let x1 = (right - viewport.x) * viewport.scale;
                let y0 = (viewport.y + viewport.height - top) * viewport.scale;
                let y1 = (viewport.y + viewport.height - bottom) * viewport.scale;
                let sx = (x1 - x0) / pixmap.width() as f32;
                let sy = (y1 - y0) / pixmap.height() as f32;
                let image_transform = Transform::from_row(sx, 0.0, 0.0, sy, x0, y0);
                canvas.draw_pixmap(
                    0,
                    0,
                    pixmap.as_ref(),
                    &PixmapPaint {
                        opacity: alpha.clamp(0.0, 1.0),
                        quality: tiny_skia::FilterQuality::Nearest,
                        ..PixmapPaint::default()
                    },
                    image_transform,
                    mask,
                );
            } else {
                let rect = rect_path(*bbox);
                let mut paint = Paint::default();
                paint.set_color(Color::from_rgba8(220, 220, 220, 255));
                canvas.fill_path(&rect, &paint, FillRule::Winding, transform, mask);
            }
        }
        DrawOp::Shading {
            bbox,
            shading,
            alpha,
            flip_y,
        } => {
            if let ShadingKind::Sampled {
                clip: _,
                background: _,
                width,
                height,
                pixels,
                ..
            } = &shading.kind
            {
                let Some(size) = IntSize::from_wh(*width, *height) else {
                    return Ok(());
                };
                let Some(pixmap) = Pixmap::from_vec((**pixels).clone(), size) else {
                    return Ok(());
                };
                let left = bbox.left as f32 / 1_000_000.0;
                let right = bbox.right as f32 / 1_000_000.0;
                let top = bbox.top as f32 / 1_000_000.0;
                let bottom = bbox.bottom as f32 / 1_000_000.0;
                let x0 = (left - viewport.x) * viewport.scale;
                let x1 = (right - viewport.x) * viewport.scale;
                let y0 = (viewport.y + viewport.height - top) * viewport.scale;
                let y1 = (viewport.y + viewport.height - bottom) * viewport.scale;
                let sx = (x1 - x0) / pixmap.width() as f32;
                let sy = (y1 - y0) / pixmap.height() as f32;
                let transform = if *flip_y {
                    Transform::from_row(sx, 0.0, 0.0, -sy, x0, y1)
                } else {
                    Transform::from_row(sx, 0.0, 0.0, sy, x0, y0)
                };
                canvas.draw_pixmap(
                    0,
                    0,
                    pixmap.as_ref(),
                    &PixmapPaint {
                        opacity: alpha.clamp(0.0, 1.0),
                        quality: tiny_skia::FilterQuality::Bilinear,
                        ..PixmapPaint::default()
                    },
                    transform,
                    mask,
                );
                return Ok(());
            }
            let stops = shading
                .stops
                .iter()
                .map(|(position, color)| {
                    GradientStop::new(
                        position.clamp(0.0, 1.0),
                        Color::from_rgba(
                            color[0],
                            color[1],
                            color[2],
                            (color[3] * alpha).clamp(0.0, 1.0),
                        )
                        .unwrap_or(Color::BLACK),
                    )
                })
                .collect::<Vec<_>>();
            let gradient = match &shading.kind {
                ShadingKind::Axial { start, end } => LinearGradient::new(
                    tiny_skia::Point::from_xy(start[0], start[1]),
                    tiny_skia::Point::from_xy(end[0], end[1]),
                    stops,
                    SpreadMode::Pad,
                    Transform::identity(),
                ),
                ShadingKind::Radial {
                    start,
                    start_radius,
                    end,
                    end_radius,
                } => RadialGradient::new(
                    tiny_skia::Point::from_xy(start[0], start[1]),
                    *start_radius,
                    tiny_skia::Point::from_xy(end[0], end[1]),
                    *end_radius,
                    stops,
                    SpreadMode::Pad,
                    Transform::identity(),
                ),
                ShadingKind::Sampled { .. } => None,
            };
            if let Some(gradient) = gradient {
                let path = rect_path(*bbox);
                let paint = Paint {
                    shader: gradient,
                    anti_alias: true,
                    ..Paint::default()
                };
                canvas.fill_path(&path, &paint, FillRule::Winding, transform, mask);
            }
        }
        DrawOp::SoftMask {
            mask: mask_list,
            luminance,
            transfer,
            ops,
        } => {
            let mut mask_pixmap =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a soft mask".to_string(),
                })?;
            {
                let mut mask_canvas = mask_pixmap.as_mut();
                for child in mask_list.ops.as_slice() {
                    draw_op(&mut mask_canvas, child, transform, viewport, None)?;
                }
            }
            let mut local = Mask::from_pixmap(
                mask_pixmap.as_ref(),
                if *luminance {
                    tiny_skia::MaskType::Luminance
                } else {
                    tiny_skia::MaskType::Alpha
                },
            );
            if let Some(transfer) = transfer {
                for value in local.data_mut() {
                    *value = transfer[*value as usize];
                }
            }
            if let Some(parent) = mask {
                for (dst, value) in local.data_mut().iter_mut().zip(parent.data()) {
                    *dst = (*dst).min(*value);
                }
            }
            let mut temp =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a soft-masked group".to_string(),
                })?;
            {
                let mut temp_canvas = temp.as_mut();
                for child in ops {
                    draw_op(&mut temp_canvas, child, transform, viewport, None)?;
                }
            }
            canvas.draw_pixmap(
                0,
                0,
                temp.as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                Some(&local),
            );
        }
        DrawOp::Group { alpha, blend, ops } => {
            let mut temp =
                Pixmap::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a transparency group".to_string(),
                })?;
            {
                let mut temp_canvas = temp.as_mut();
                for child in ops {
                    draw_op(&mut temp_canvas, child, transform, viewport, None)?;
                }
            }
            canvas.draw_pixmap(
                0,
                0,
                temp.as_ref(),
                &PixmapPaint {
                    opacity: alpha.clamp(0.0, 1.0),
                    blend_mode: blend_mode(*blend),
                    ..PixmapPaint::default()
                },
                Transform::identity(),
                mask,
            );
        }
        DrawOp::Clip {
            bbox,
            segments,
            ops,
        } => {
            // Build a device mask from the exact clip path, or its bbox when
            // the content supplied no segments.
            let clip_path = if segments.is_empty() {
                rect_path(*bbox)
            } else {
                build_path(segments).unwrap_or_else(|| rect_path(*bbox))
            };
            let mut local =
                Mask::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                    message: "cannot allocate a clip mask".to_string(),
                })?;
            local.fill_path(&clip_path, FillRule::Winding, true, transform);
            let combined = match mask {
                Some(parent) => {
                    let mut combined =
                        Mask::new(canvas.width(), canvas.height()).ok_or_else(|| RenderError {
                            message: "cannot allocate a clip mask".to_string(),
                        })?;
                    for ((dst, a), b) in combined
                        .data_mut()
                        .iter_mut()
                        .zip(parent.data())
                        .zip(local.data())
                    {
                        *dst = (*a).min(*b);
                    }
                    combined
                }
                None => local,
            };
            for child in ops {
                draw_op(canvas, child, transform, viewport, Some(&combined))?;
            }
        }
    }
    Ok(())
}

fn blend_mode(mode: crate::BlendMode) -> tiny_skia::BlendMode {
    use crate::BlendMode as B;
    use tiny_skia::BlendMode as T;
    match mode {
        B::Normal => T::SourceOver,
        B::Multiply => T::Multiply,
        B::Screen => T::Screen,
        B::Overlay => T::Overlay,
        B::Darken => T::Darken,
        B::Lighten => T::Lighten,
        B::ColorDodge => T::ColorDodge,
        B::ColorBurn => T::ColorBurn,
        B::HardLight => T::HardLight,
        B::SoftLight => T::SoftLight,
        B::Difference => T::Difference,
        B::Exclusion => T::Exclusion,
        B::Hue => T::Hue,
        B::Saturation => T::Saturation,
        B::Color => T::Color,
        B::Luminosity => T::Luminosity,
    }
}

fn decode_image(image: &ImageData) -> Option<Pixmap> {
    let (width, height, mut rgba) = decode_image_rgba(image)?;
    if let Some(smask) = &image.smask {
        let (mask_width, mask_height, mask) = decode_image_rgba(smask)?;
        for y in 0..height {
            let my = (y as u64 * mask_height as u64 / height as u64) as u32;
            for x in 0..width {
                let mx = (x as u64 * mask_width as u64 / width as u64) as u32;
                let mask_index = (my as usize * mask_width as usize + mx as usize) * 4;
                let alpha = mask[mask_index] as u32;
                let index = (y as usize * width as usize + x as usize) * 4;
                rgba[index + 3] = ((rgba[index + 3] as u32 * alpha) / 255) as u8;
            }
        }
    }
    let size = IntSize::from_wh(width, height)?;
    Pixmap::from_vec(rgba, size)
}

fn decode_image_rgba(image: &ImageData) -> Option<(u32, u32, Vec<u8>)> {
    match image.filter {
        ImageFilter::Dct => {
            let mut decoder =
                jpeg_decoder::Decoder::new(std::io::Cursor::new(image.data.as_slice()));
            let pixels = decoder.decode().ok()?;
            let info = decoder.info()?;
            let mut rgba = Vec::with_capacity(info.width as usize * info.height as usize * 4);
            match info.pixel_format {
                jpeg_decoder::PixelFormat::L8 => {
                    for value in pixels {
                        rgba.extend_from_slice(&[value, value, value, 255]);
                    }
                }
                jpeg_decoder::PixelFormat::RGB24 => {
                    let (pixels, _) = pixels.as_chunks::<3>();
                    for pixel in pixels {
                        rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
                    }
                }
                jpeg_decoder::PixelFormat::CMYK32 => {
                    let (pixels, _) = pixels.as_chunks::<4>();
                    for pixel in pixels {
                        let rgb = crate::cmyk::to_rgb(pixel[0], pixel[1], pixel[2], pixel[3]);
                        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                }
                jpeg_decoder::PixelFormat::L16 => return None,
            }
            Some((info.width as u32, info.height as u32, rgba))
        }
        ImageFilter::Jbig2 { ref globals } => {
            decode_jbig2_image_rgba(image, globals.as_ref().map(|data| data.as_slice()))
        }
        ImageFilter::Jpx => decode_jpx_image_rgba(image),
        ImageFilter::Raw => decode_raw_image_rgba(image),
    }
}

fn decode_jbig2_image_rgba(
    image: &ImageData,
    globals_data: Option<&[u8]>,
) -> Option<(u32, u32, Vec<u8>)> {
    struct GrayDecoder {
        data: Vec<u8>,
        position: usize,
    }

    impl hayro_jbig2::Decoder for GrayDecoder {
        fn push_pixel(&mut self, black: bool) {
            if let Some(slot) = self.data.get_mut(self.position) {
                *slot = if black { 0 } else { 255 };
            }
            self.position += 1;
        }

        fn push_pixel_chunk(&mut self, black: bool, chunk_count: u32) {
            let count = chunk_count as usize * 8;
            let start = self.position.min(self.data.len());
            let end = self.position.saturating_add(count).min(self.data.len());
            self.data[start..end].fill(if black { 0 } else { 255 });
            self.position += count;
        }

        fn next_line(&mut self) {}
    }

    let settings = hayro_jbig2::DecodeSettings::default();
    let globals = match globals_data {
        Some(data) => Some(hayro_jbig2::Globals::new(data, &settings).ok()?),
        None => None,
    };
    let page =
        hayro_jbig2::Page::new_embedded(image.data.as_slice(), globals.as_ref(), &settings).ok()?;
    let width = page.width();
    let height = page.height();
    if width == 0 || height == 0 {
        return None;
    }
    let mut decoder = GrayDecoder {
        data: vec![255; width as usize * height as usize],
        position: 0,
    };
    page.decode(&mut decoder).ok()?;
    let mut rgba = Vec::with_capacity(decoder.data.len() * 4);
    for value in decoder.data {
        rgba.extend_from_slice(&[value, value, value, 255]);
    }
    Some((width, height, rgba))
}

fn decode_jpx_image_rgba(image: &ImageData) -> Option<(u32, u32, Vec<u8>)> {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(image.data.as_slice(), &settings).ok()?;
    let width = jpx.width();
    let height = jpx.height();
    let components = jpx.color_space().num_channels() as usize;
    let has_alpha = jpx.has_alpha();
    let channels = components + usize::from(has_alpha);
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).ok()?;
    let samples = decoded.data_u8();
    if width == 0 || height == 0 || samples.len() < width as usize * height as usize * channels {
        return None;
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for pixel in samples.chunks_exact(channels) {
        let color = match components {
            1 => [pixel[0], pixel[0], pixel[0]],
            4 => crate::cmyk::to_rgb(pixel[0], pixel[1], pixel[2], pixel[3]),
            _ => [pixel[0], pixel[1], pixel[2]],
        };
        let alpha = if has_alpha { pixel[components] } else { 255 };
        rgba.extend_from_slice(&[color[0], color[1], color[2], alpha]);
    }
    Some((width, height, rgba))
}

fn decode_raw_image_rgba(image: &ImageData) -> Option<(u32, u32, Vec<u8>)> {
    let width = image.width as usize;
    let height = image.height as usize;
    let bits = image.bits_per_component as usize;
    if width == 0 || height == 0 || !(1..=16).contains(&bits) {
        return None;
    }
    let components = match image.color_space {
        ImageColorSpace::Gray | ImageColorSpace::Indexed => 1,
        ImageColorSpace::Rgb => 3,
        ImageColorSpace::Cmyk => 4,
    };
    let row_bytes = (width * components * bits).div_ceil(8);
    if image.data.len() < row_bytes * height {
        return None;
    }
    let maximum = (1u32 << bits) - 1;
    let to_byte = |value: u32| -> u8 {
        match bits {
            8 => value as u8,
            16 => (value >> 8) as u8,
            _ => ((value * 255 + maximum / 2) / maximum) as u8,
        }
    };
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let row_start = y * row_bytes * 8;
        for x in 0..width {
            let mut samples = [0u32; 4];
            for (component, sample) in samples.iter_mut().enumerate().take(components) {
                let bit = row_start + (x * components + component) * bits;
                let mut value = 0u32;
                for offset in 0..bits {
                    let position = bit + offset;
                    let byte = image.data[position / 8];
                    value = (value << 1) | u32::from((byte >> (7 - position % 8)) & 1);
                }
                *sample = value;
            }
            let alpha_index = rgba.len() + 3;
            match image.color_space {
                ImageColorSpace::Indexed => {
                    let entry = image
                        .palette
                        .as_ref()
                        .and_then(|palette| palette.get(samples[0] as usize))
                        .copied()
                        .unwrap_or([0, 0, 0]);
                    rgba.extend_from_slice(&[entry[0], entry[1], entry[2], 255]);
                }
                ImageColorSpace::Gray => {
                    let gray = to_byte(samples[0]);
                    rgba.extend_from_slice(&[gray, gray, gray, 255]);
                }
                ImageColorSpace::Rgb => {
                    rgba.extend_from_slice(&[
                        to_byte(samples[0]),
                        to_byte(samples[1]),
                        to_byte(samples[2]),
                        255,
                    ]);
                }
                ImageColorSpace::Cmyk => {
                    let rgb = crate::cmyk::to_rgb(
                        to_byte(samples[0]),
                        to_byte(samples[1]),
                        to_byte(samples[2]),
                        to_byte(samples[3]),
                    );
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
            if let Some(ranges) = &image.mask_ranges {
                let values: Vec<i64> = match image.color_space {
                    ImageColorSpace::Indexed => rgba[alpha_index - 3..alpha_index]
                        .iter()
                        .map(|value| i64::from(*value))
                        .collect(),
                    ImageColorSpace::Gray => vec![i64::from(samples[0])],
                    ImageColorSpace::Rgb => {
                        samples[..3].iter().map(|value| i64::from(*value)).collect()
                    }
                    ImageColorSpace::Cmyk => {
                        samples[..4].iter().map(|value| i64::from(*value)).collect()
                    }
                };
                let masked = values.len() * 2 <= ranges.len()
                    && values.iter().enumerate().all(|(index, value)| {
                        ranges[index * 2] <= *value && *value <= ranges[index * 2 + 1]
                    });
                if masked {
                    rgba[alpha_index] = 0;
                }
            }
        }
    }
    Some((width as u32, height as u32, rgba))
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
    use std::sync::Arc;
    use torcular_layout::{Point, Rect};

    #[test]
    fn rotated_viewport_swaps_pixel_dimensions() {
        let page = PageBox {
            rotate: 90,
            ..PageBox::default()
        };
        let viewport = Viewport::from_page_box(&page, 72.0);
        assert_eq!(viewport.pixel_width(), 792);
        assert_eq!(viewport.pixel_height(), 612);
    }

    #[test]
    fn indexed_image_uses_palette_and_colour_key_mask() {
        let image = ImageData {
            width: 2,
            height: 1,
            bits_per_component: 8,
            color_space: ImageColorSpace::Indexed,
            filter: ImageFilter::Raw,
            data: Arc::new(vec![0, 1]),
            palette: Some(Arc::new(vec![[0, 0, 0], [0, 255, 0]])),
            mask_ranges: Some(Arc::new(vec![0, 0, 0, 0, 0, 0])),
            smask: None,
        };
        let (_, _, rgba) = decode_image_rgba(&image).expect("decodes");
        assert_eq!(rgba, vec![0, 0, 0, 0, 0, 255, 0, 255]);
    }

    #[test]
    fn a_soft_mask_modulates_the_group_alpha() {
        let rect = |color: [f32; 4]| DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(0, 0)),
                PathSegment::LineTo(Point::new(100_000_000, 0)),
                PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
                PathSegment::LineTo(Point::new(0, 100_000_000)),
                PathSegment::Close,
            ],
            bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
            fill: Some(color),
            stroke: None,
            width: 1.0,
            even_odd: false,
        };
        let list = DisplayList {
            ops: vec![DrawOp::SoftMask {
                mask: Arc::new(DisplayList {
                    ops: vec![rect([0.5, 0.5, 0.5, 1.0])],
                }),
                luminance: true,
                transfer: None,
                ops: vec![rect([1.0, 0.0, 0.0, 1.0])],
            }],
        };
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let offset = (50 * pixmap.width() as usize + 50) * 4;
        let pixel = &pixmap.data()[offset..offset + 4];
        assert!(pixel[0] > 240 && pixel[1] > 100 && pixel[1] < 160);
    }

    #[test]
    fn a_transparency_group_blends_with_the_background() {
        let list = DisplayList {
            ops: vec![DrawOp::Group {
                alpha: 0.5,
                blend: crate::BlendMode::Normal,
                ops: vec![DrawOp::Path {
                    segments: vec![
                        PathSegment::MoveTo(Point::new(0, 0)),
                        PathSegment::LineTo(Point::new(100_000_000, 0)),
                        PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
                        PathSegment::LineTo(Point::new(0, 100_000_000)),
                        PathSegment::Close,
                    ],
                    bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                    fill: Some([1.0, 0.0, 0.0, 1.0]),
                    stroke: None,
                    width: 1.0,
                    even_odd: false,
                }],
            }],
        };
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let offset = (50 * pixmap.width() as usize + 50) * 4;
        let pixel = &pixmap.data()[offset..offset + 4];
        assert!(pixel[0] > 240 && pixel[1] > 100 && pixel[1] < 160);
    }

    #[test]
    fn an_axial_shading_interpolates_across_the_page() {
        let list = DisplayList {
            ops: vec![DrawOp::Shading {
                bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                shading: Arc::new(crate::ShadingData {
                    kind: crate::ShadingKind::Axial {
                        start: [0.0, 50.0],
                        end: [100.0, 50.0],
                    },
                    stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])],
                    extend: [true, true],
                    background: None,
                    bbox: None,
                }),
                flip_y: false,
                alpha: 1.0,
            }],
        };
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let left = (50 * pixmap.width() as usize + 5) * 4;
        let right = (50 * pixmap.width() as usize + 95) * 4;
        assert!(pixmap.data()[left] > pixmap.data()[left + 2]);
        assert!(pixmap.data()[right + 2] > pixmap.data()[right]);
    }

    #[test]
    fn a_clip_group_masks_outside_pixels() {
        let list = DisplayList {
            ops: vec![DrawOp::Clip {
                bbox: Rect::new(0, 0, 10_000_000, 10_000_000),
                segments: Vec::new(),
                ops: vec![DrawOp::Path {
                    segments: vec![
                        PathSegment::MoveTo(Point::new(0, 0)),
                        PathSegment::LineTo(Point::new(100_000_000, 0)),
                        PathSegment::LineTo(Point::new(100_000_000, 100_000_000)),
                        PathSegment::LineTo(Point::new(0, 100_000_000)),
                        PathSegment::Close,
                    ],
                    bbox: Rect::new(0, 0, 100_000_000, 100_000_000),
                    fill: Some([1.0, 0.0, 0.0, 1.0]),
                    stroke: None,
                    width: 1.0,
                    even_odd: false,
                }],
            }],
        };
        let viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            scale: 1.0,
            rotate: 0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let inside = (95 * pixmap.width() as usize + 5) * 4;
        let outside = (50 * pixmap.width() as usize + 50) * 4;
        assert_eq!(&pixmap.data()[inside..inside + 4], &[255, 0, 0, 255]);
        assert_eq!(&pixmap.data()[outside..outside + 4], &[255, 255, 255, 255]);
    }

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
            rotate: 0,
        };
        let pixmap = render(&list, &viewport).unwrap();
        let offset = (50 * pixmap.width() as usize + 50) * 4;
        assert_eq!(&pixmap.data()[offset..offset + 4], &[255, 0, 0, 255]);
    }
}
