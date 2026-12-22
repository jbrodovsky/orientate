//! SVG figures for the user guide, drawn in Rust with `plotters`.
//!
//! An example builds a [`Figure`] from a run and saves it when [`requested`]. The SVG lands in
//! `docs/examples/figures/`, where the guide's pages embed it.
//!
//! # Examples
//!
//! ```
//! use orientate_examples::figure::{Color, Figure};
//!
//! let figure = Figure::new("time (s)", "position").line("reference", Color::Black, [(0.0, 0.0), (1.0, 0.5)]);
//! assert!(format!("{figure:?}").contains("reference"));
//! ```

use std::fmt;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};

use plotters::prelude::{ChartBuilder, IntoDrawingArea, LineSeries, PathElement, RGBColor, SVGBackend, WHITE};
use plotters::style::{Color as _, ShapeStyle};

/// Figure size in pixels, for a time series.
const SERIES_SIZE: (u32, u32) = (800, 350);
/// Figure size in pixels, for a plan view.
const PLAN_SIZE: (u32, u32) = (800, 500);
/// Space around the plot area, in pixels.
const MARGIN: u32 = 10;
/// Height of the x axis labels, in pixels.
const X_LABEL_AREA: u32 = 35;
/// Width of the y axis labels, in pixels.
const Y_LABEL_AREA: u32 = 60;
/// Fraction of the data range added above and below so lines don't touch the frame.
const PADDING: f64 = 0.08;

/// Whether the program was run with `--figure`.
///
/// # Returns
///
/// `true` if any command-line argument is `--figure`.
///
/// # Examples
///
/// ```
/// assert!(!orientate_examples::figure::requested());
/// ```
pub fn requested() -> bool {
    std::env::args().any(|argument| argument == "--figure")
}

/// A color from the figure palette.
///
/// # Examples
///
/// ```
/// use orientate_examples::figure::Color;
///
/// assert_ne!(Color::Blue, Color::Orange);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// The path or reference.
    Black,
    /// The first result.
    Blue,
    /// A second result.
    Orange,
    /// A third result.
    Green,
    /// Bounds and limits.
    Red,
    /// Secondary detail.
    Grey,
}

impl Color {
    /// The color as RGB.
    const fn rgb(self) -> RGBColor {
        match self {
            Self::Black => RGBColor(0x20, 0x21, 0x24),
            Self::Blue => RGBColor(0x1a, 0x73, 0xe8),
            Self::Orange => RGBColor(0xe8, 0x71, 0x0a),
            Self::Green => RGBColor(0x18, 0x80, 0x38),
            Self::Red => RGBColor(0xd9, 0x30, 0x25),
            Self::Grey => RGBColor(0x9a, 0xa0, 0xa6),
        }
    }
}

/// One labelled line.
#[derive(Clone, Debug)]
struct Series {
    /// Legend text; empty for no legend entry.
    label: String,
    /// Line color.
    color: Color,
    /// The `(x, y)` points, in drawing order.
    points: Vec<(f64, f64)>,
}

/// A line chart for a guide page.
///
/// Lines are drawn in the order they are added.
///
/// # Examples
///
/// ```no_run
/// use orientate_examples::figure::{Color, Figure};
///
/// let path = Figure::new("x (m)", "y (m)")
///     .plan_view()
///     .line("path", Color::Black, [(0.0, 0.0), (10.0, 0.0)])
///     .save("demo")?;
/// assert!(path.ends_with("demo.svg"));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Figure {
    /// The x axis label.
    x_label: String,
    /// The y axis label.
    y_label: String,
    /// What to draw.
    series: Vec<Series>,
    /// Whether a unit of x is drawn as long as a unit of y.
    plan_view: bool,
}

impl Figure {
    /// An empty figure with axis labels.
    ///
    /// # Arguments
    ///
    /// * `x_label` - The x axis label.
    /// * `y_label` - The y axis label.
    ///
    /// # Returns
    ///
    /// A figure with nothing on it.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::figure::Figure;
    ///
    /// assert!(format!("{:?}", Figure::new("time (s)", "error (m)")).contains("error (m)"));
    /// ```
    pub fn new(x_label: &str, y_label: &str) -> Self {
        Self {
            x_label: x_label.to_owned(),
            y_label: y_label.to_owned(),
            series: Vec::new(),
            plan_view: false,
        }
    }

    /// Draws both axes to the same scale, as on a map.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::figure::Figure;
    ///
    /// assert!(format!("{:?}", Figure::new("x", "y").plan_view()).contains("plan_view: true"));
    /// ```
    #[must_use]
    pub const fn plan_view(mut self) -> Self {
        self.plan_view = true;
        self
    }

    /// Adds a line.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text; empty for none.
    /// * `color` - Line color.
    /// * `points` - `(x, y)` points, in drawing order.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("x", "y").line("path", Color::Black, [(0.0, 0.0), (1.0, 1.0)]);
    /// assert!(format!("{figure:?}").contains("path"));
    /// ```
    #[must_use]
    pub fn line(mut self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.series.push(Series {
            label: label.to_owned(),
            color,
            points: points.into_iter().collect(),
        });
        self
    }

    /// Draws the figure to `docs/examples/figures/<name>.svg`.
    ///
    /// # Arguments
    ///
    /// * `name` - The file name, without `.svg`.
    ///
    /// # Returns
    ///
    /// The path written.
    ///
    /// # Errors
    ///
    /// Any I/O or drawing error. A figure with no finite points is an `InvalidInput` error.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::figure::Figure;
    ///
    /// assert!(Figure::new("x", "y").save("empty").is_err());
    /// ```
    pub fn save(&self, name: &str) -> io::Result<PathBuf> {
        let (x_range, y_range) = self
            .ranges()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the figure has no finite points"))?;
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/examples/figures");
        fs::create_dir_all(&directory)?;
        let path = directory.join(format!("{name}.svg"));
        self.draw(&path, x_range, y_range)?;
        Ok(path)
    }

    /// The figure's size in pixels.
    const fn size(&self) -> (u32, u32) {
        if self.plan_view { PLAN_SIZE } else { SERIES_SIZE }
    }

    /// Draws the chart over the given ranges.
    fn draw(&self, path: &Path, x_range: Range<f64>, y_range: Range<f64>) -> io::Result<()> {
        let root = SVGBackend::new(path, self.size()).into_drawing_area();
        root.fill(&WHITE).map_err(drawing)?;
        let mut chart = ChartBuilder::on(&root)
            .margin(MARGIN)
            .x_label_area_size(X_LABEL_AREA)
            .y_label_area_size(Y_LABEL_AREA)
            .build_cartesian_2d(x_range, y_range)
            .map_err(drawing)?;
        chart
            .configure_mesh()
            .disable_mesh()
            .x_desc(self.x_label.as_str())
            .y_desc(self.y_label.as_str())
            .draw()
            .map_err(drawing)?;
        for series in &self.series {
            let style = ShapeStyle::from(series.color.rgb()).stroke_width(2);
            let drawn = chart
                .draw_series(LineSeries::new(series.points.iter().copied(), style))
                .map_err(drawing)?;
            if !series.label.is_empty() {
                drawn
                    .label(series.label.as_str())
                    .legend(move |(x, y)| PathElement::new(vec![(x, y), (x.saturating_add(20), y)], style));
            }
        }
        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.8))
            .draw()
            .map_err(drawing)?;
        root.present().map_err(drawing)
    }

    /// The x and y ranges covering every finite point.
    fn ranges(&self) -> Option<(Range<f64>, Range<f64>)> {
        let points = || self.series.iter().flat_map(|series| series.points.iter());
        let (x_low, x_high) = extent(points().map(|point| point.0))?;
        let (y_low, y_high) = extent(points().map(|point| point.1))?;
        let y_padding = PADDING * (y_high - y_low).max(1e-3);
        let y_range = (y_low - y_padding)..(y_high + y_padding);
        if !self.plan_view {
            return Some((x_low..x_high.max(x_low + 1e-3), y_range));
        }
        Some(self.equal_scale(x_low..x_high, y_range))
    }

    /// Widens whichever range is too narrow for one unit of x to match one unit of y on screen.
    fn equal_scale(&self, x_range: Range<f64>, y_range: Range<f64>) -> (Range<f64>, Range<f64>) {
        let (width, height) = self.size();
        let plot_width = f64::from(
            width
                .saturating_sub(Y_LABEL_AREA)
                .saturating_sub(MARGIN.saturating_mul(2)),
        );
        let plot_height = f64::from(
            height
                .saturating_sub(X_LABEL_AREA)
                .saturating_sub(MARGIN.saturating_mul(2)),
        );
        let x_span = (x_range.end - x_range.start) * (1.0 + 2.0 * PADDING);
        let units_per_pixel = (x_span / plot_width).max((y_range.end - y_range.start) / plot_height);
        let centred = |range: &Range<f64>, pixels: f64| {
            let middle = f64::midpoint(range.start, range.end);
            let half = 0.5 * units_per_pixel * pixels;
            (middle - half)..(middle + half)
        };
        (centred(&x_range, plot_width), centred(&y_range, plot_height))
    }
}

/// The smallest and largest finite values, or `None` if there are none.
fn extent(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    values.filter(|value| value.is_finite()).fold(None, |extent, value| {
        Some(extent.map_or((value, value), |(low, high): (f64, f64)| {
            (low.min(value), high.max(value))
        }))
    })
}

/// Wraps a `plotters` error as an `io::Error`.
fn drawing<E: fmt::Display>(error: E) -> io::Error {
    io::Error::other(error.to_string())
}
