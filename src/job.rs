//! Cancellable, pollable progressive page rendering.
//!
//! [`RenderJob`] is the host-facing form of the horizontal-band scheduler:
//! instead of blocking in [`crate::render`] until the whole page is done, the
//! caller hands time to [`RenderJob::poll`] and gets a [`JobState`] back after
//! each slice.  Bands are derived from the same [`BandSchedule`] the parallel
//! renderer uses, so there is one definition of where a band starts.
//!
//! The final bitmap is byte-identical to the synchronous render: each band is
//! painted with the page's original transform into a full-page scratch pixmap
//! (see [`crate::cpu::render_band_into`]) rather than through the translated
//! tile transform, because the latter can shift analytic antialiasing by one
//! coverage step at the seam.

use std::time::{Duration, Instant};

use tiny_skia::Pixmap;

use crate::cpu::{flatten_over_white, render_band_into, BandSchedule};
use crate::{DisplayList, RenderError, Viewport};

/// How the page is divided into bands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderOptions {
    /// Target band height in device pixels.  `None` derives roughly
    /// [`DEFAULT_BANDS`] near-equal bands from the page height.
    pub band_height: Option<u32>,
}

/// The default number of bands a job splits the page into when no explicit
/// band height is requested.
pub const DEFAULT_BANDS: u32 = 8;

impl RenderOptions {
    /// Requests bands of at most `band_height` device rows.
    pub fn with_band_height(band_height: u32) -> Self {
        Self {
            band_height: Some(band_height.max(1)),
        }
    }
}

/// The observable state of a [`RenderJob`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobState {
    /// No work has been attempted yet.
    Pending,
    /// Work remains; call [`RenderJob::poll`] again.
    Running,
    /// Every band is done and [`RenderJob::bitmap`] holds the final page.
    Finished,
    /// [`RenderJob::cancel`] stopped the job before the next band started.
    Cancelled,
    /// A band render failed; the page is not usable.
    Failed(RenderError),
}

impl JobState {
    /// True only when the job reached [`JobState::Finished`].
    pub fn is_finished(&self) -> bool {
        matches!(self, Self::Finished)
    }
}

/// A page render advanced in horizontal bands by [`RenderJob::poll`].
pub struct RenderJob {
    list: DisplayList,
    viewport: Viewport,
    schedule: BandSchedule,
    next_band: u32,
    /// Full-page transparent scratch the current band is painted into.
    working: Pixmap,
    /// Full-page transparent result; bands are copied here as they finish.
    output: Pixmap,
    /// The flattened (over paper) page, present only once finished.
    finished: Option<Pixmap>,
    state: JobState,
    cancelled: bool,
}

impl RenderJob {
    /// Creates a job for `list` at `viewport`'s pixel size.  The display list
    /// is cloned so the job owns the work it advances; `options` chooses the
    /// band height.
    pub fn new(list: &DisplayList, viewport: &Viewport, options: RenderOptions) -> Self {
        let width = viewport.pixel_width();
        let height = viewport.pixel_height();
        let schedule = match options.band_height {
            Some(band_height) => BandSchedule::from_band_height(height, band_height),
            None => BandSchedule::from_count(height, DEFAULT_BANDS),
        };
        let (working, output, state) =
            match (Pixmap::new(width, height), Pixmap::new(width, height)) {
                (Some(working), Some(output)) => (working, output, JobState::Pending),
                _ => (
                    Pixmap::new(1, 1).expect("a 1x1 pixmap always allocates"),
                    Pixmap::new(1, 1).expect("a 1x1 pixmap always allocates"),
                    JobState::Failed(RenderError {
                        message: format!("cannot allocate a {width}x{height} pixmap"),
                    }),
                ),
            };
        Self {
            list: list.clone(),
            viewport: *viewport,
            schedule,
            next_band: 0,
            working,
            output,
            finished: None,
            state,
            cancelled: false,
        }
    }

    /// The number of bands the page is split into.
    pub fn bands(&self) -> u32 {
        self.schedule.count()
    }

    /// The band height in device rows (the last band may be shorter).
    pub fn band_height(&self) -> u32 {
        self.schedule.band_height()
    }

    /// Fraction of bands completed, in `0.0..=1.0`.
    pub fn progress(&self) -> f32 {
        let bands = self.bands();
        if bands == 0 {
            return if self.is_finished() { 1.0 } else { 0.0 };
        }
        (self.next_band as f32 / bands as f32).clamp(0.0, 1.0)
    }

    /// True once every band has been rendered and flattened.
    pub fn is_finished(&self) -> bool {
        self.state.is_finished()
    }

    /// The current state without advancing work.
    pub fn state(&self) -> &JobState {
        &self.state
    }

    /// Stops the job before another band starts.  A cancelled job never
    /// exposes a partial bitmap through [`Self::bitmap`].
    pub fn cancel(&mut self) {
        if self.is_finished() || matches!(self.state, JobState::Failed(_)) {
            return;
        }
        self.cancelled = true;
        self.state = JobState::Cancelled;
    }

    /// The final page bitmap, once [`Self::is_finished`] is true.
    pub fn bitmap(&self) -> Option<&Pixmap> {
        if self.is_finished() {
            self.finished.as_ref()
        } else {
            None
        }
    }

    /// Renders bands until `budget` is spent (always completing the band in
    /// flight, so the overrun is at most one band) or the page is done.
    pub fn poll(&mut self, budget: Duration) -> JobState {
        if matches!(
            self.state,
            JobState::Finished | JobState::Cancelled | JobState::Failed(_)
        ) {
            return self.state.clone();
        }
        if self.cancelled {
            self.state = JobState::Cancelled;
            return JobState::Cancelled;
        }

        let start = Instant::now();
        while self.next_band < self.schedule.count() {
            // Cancel is honoured between bands, never inside one.
            if self.cancelled {
                self.state = JobState::Cancelled;
                return JobState::Cancelled;
            }
            let Some((y, rows)) = self.schedule.band(self.next_band) else {
                break;
            };
            if let Err(error) = render_band_into(
                &mut self.working,
                &mut self.output,
                &self.list,
                &self.viewport,
                y,
                rows,
            ) {
                self.state = JobState::Failed(error);
                return self.state.clone();
            }
            self.next_band += 1;
            if start.elapsed() >= budget {
                break;
            }
        }

        if self.next_band >= self.schedule.count() {
            let page = std::mem::replace(
                &mut self.output,
                Pixmap::new(1, 1).expect("a 1x1 pixmap always allocates"),
            );
            match flatten_over_white(page) {
                Ok(flat) => {
                    self.finished = Some(flat);
                    self.state = JobState::Finished;
                }
                Err(error) => self.state = JobState::Failed(error),
            }
        } else {
            self.state = JobState::Running;
        }
        self.state.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render, BlendMode, DrawOp, ImageColorSpace, ImageData, ImageFilter, PathSegment,
    };
    use std::sync::Arc;
    use torcular_layout::{Point, Rect};

    fn viewport() -> Viewport {
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 300.0,
            scale: 1.0,
            rotate: 0,
        }
    }

    fn rect_op(x: i64, y: i64, w: i64, h: i64, fill: Option<[f32; 4]>) -> DrawOp {
        DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(x, y)),
                PathSegment::LineTo(Point::new(x + w, y)),
                PathSegment::LineTo(Point::new(x + w, y + h)),
                PathSegment::LineTo(Point::new(x, y + h)),
                PathSegment::Close,
            ],
            bbox: Rect::new(x, y, x + w, y + h),
            fill,
            stroke: None,
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: true,
            blend: BlendMode::Normal,
        }
    }

    /// Vector content: antialiased fills at fractional offsets plus a stroked
    /// triangle whose edges cross band seams.
    fn vector_list() -> DisplayList {
        let mut ops = Vec::new();
        for i in 0..12i64 {
            let y = i * 22 * 1_000_000;
            ops.push(rect_op(
                (5 + i * 3) * 1_000_000,
                y,
                80_000_000,
                9_000_000,
                Some([0.2, 0.4, 0.9, 0.85]),
            ));
        }
        ops.push(DrawOp::Path {
            segments: vec![
                PathSegment::MoveTo(Point::new(20_300_000, 10_700_000)),
                PathSegment::LineTo(Point::new(170_600_000, 60_200_000)),
                PathSegment::LineTo(Point::new(60_100_000, 250_800_000)),
                PathSegment::Close,
            ],
            bbox: Rect::new(20_300_000, 10_700_000, 170_600_000, 250_800_000),
            fill: None,
            stroke: Some(Box::new([0.8, 0.1, 0.1, 1.0])),
            width: 1.7,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: false,
            blend: BlendMode::Normal,
        });
        DisplayList { ops }
    }

    /// Text content: glyph-run placeholders at exact layout geometry.
    fn text_list() -> DisplayList {
        let mut ops = Vec::new();
        for i in 0..20i64 {
            let y = i * 13 * 1_000_000;
            ops.push(DrawOp::GlyphRun {
                font: "F1".to_string(),
                size: 9.0,
                origin: Point::new((10 + i) * 1_000_000, y),
                text: "Ag".to_string(),
                bbox: Rect::new(
                    (10 + i) * 1_000_000,
                    y,
                    (20 + i) * 1_000_000,
                    y + 9_000_000,
                ),
                blend: BlendMode::Normal,
            });
        }
        DisplayList { ops }
    }

    /// Image content: a raw RGB texture under a translucent vector wash.
    fn image_list() -> DisplayList {
        let data: Vec<u8> = (0..64u32 * 64)
            .flat_map(|i| {
                let x = (i % 64) as u8;
                let y = (i / 64) as u8;
                [x.wrapping_mul(3), y.wrapping_mul(5), x ^ y]
            })
            .collect();
        let image = Arc::new(ImageData {
            lab: false,
            mask_image: None,
            width: 64,
            height: 64,
            bits_per_component: 8,
            color_space: ImageColorSpace::Rgb,
            filter: ImageFilter::Raw,
            data: Arc::new(data),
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
        DisplayList {
            ops: vec![
                DrawOp::Image {
                    bbox: Rect::new(20_000_000, 40_000_000, 180_000_000, 240_000_000),
                    image,
                    matrix: [160.0, 0.0, 0.0, 200.0, 20.0, 40.0],
                    tint: None,
                    ink: None,
                    intent: 0,
                    bpc: None,
                    alpha: 1.0,
                    blend: BlendMode::Normal,
                },
                rect_op(0, 0, 100_000_000, 50_000_000, Some([0.9, 0.2, 0.7, 0.5])),
            ],
        }
    }

    fn fixtures() -> [(&'static str, DisplayList); 3] {
        [
            ("text", text_list()),
            ("vector", vector_list()),
            ("image", image_list()),
        ]
    }

    fn run_job(list: &DisplayList) -> (u32, u32, Vec<u8>) {
        let vp = viewport();
        let mut job = RenderJob::new(list, &vp, RenderOptions::with_band_height(29));
        let mut guard = 0u32;
        loop {
            match job.poll(Duration::from_millis(1)) {
                JobState::Finished => break,
                JobState::Pending | JobState::Running => {}
                other => panic!("unexpected job state {other:?}"),
            }
            guard += 1;
            assert!(guard < 10_000, "job did not finish");
        }
        let bitmap = job.bitmap().expect("finished job exposes a bitmap");
        (bitmap.width(), bitmap.height(), bitmap.data().to_vec())
    }

    #[test]
    fn render_job_matches_synchronous_render() {
        let vp = viewport();
        for (name, list) in fixtures() {
            let sync = render(&list, &vp).unwrap();
            let (width, height, data) = run_job(&list);
            assert_eq!(width, sync.width(), "{name}: width");
            assert_eq!(height, sync.height(), "{name}: height");
            assert_eq!(data, sync.data(), "{name}: pixels must be byte-identical");
        }
    }

    #[test]
    fn poll_stops_within_one_band_of_its_budget() {
        let vp = viewport();
        let list = vector_list();
        let sync_time = {
            let start = Instant::now();
            render(&list, &vp).unwrap();
            start.elapsed()
        };
        let mut job = RenderJob::new(&list, &vp, RenderOptions::with_band_height(29));
        assert!(job.bands() > 1, "fixture must split into several bands");

        let budget = Duration::from_nanos(1);
        let start = Instant::now();
        let state = job.poll(budget);
        let elapsed = start.elapsed();

        // A 1 ns budget cannot cover a band, so exactly the band in flight
        // completes and the poll returns Running.
        assert_eq!(state, JobState::Running);
        assert_eq!(job.next_band, 1, "one band advanced");
        assert!(job.progress() > 0.0 && job.progress() < 1.0);
        // Generous bound: budget plus at most one band (<= one full page).
        assert!(
            elapsed <= budget + sync_time + Duration::from_millis(50),
            "poll took {elapsed:?}, budget {budget:?}, page {sync_time:?}"
        );
    }

    #[test]
    fn cancel_stops_before_the_next_band() {
        let vp = viewport();
        let list = vector_list();
        let mut job = RenderJob::new(&list, &vp, RenderOptions::with_band_height(29));
        assert!(job.bands() > 1);

        let state = job.poll(Duration::from_nanos(1));
        assert_eq!(state, JobState::Running);
        let done_before = job.next_band;
        assert_eq!(done_before, 1);

        job.cancel();
        assert_eq!(job.state(), &JobState::Cancelled);
        assert!(!job.is_finished());
        assert!(job.bitmap().is_none(), "no partial bitmap");

        // Further polls must not start another band.
        assert_eq!(job.poll(Duration::from_millis(1)), JobState::Cancelled);
        assert_eq!(job.next_band, done_before, "cancel stopped before a band");
        assert!(job.bitmap().is_none());
    }
}
