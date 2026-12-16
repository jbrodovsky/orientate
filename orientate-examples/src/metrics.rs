//! Metrics that closed-loop tests assert on.
//!
//! [`TrackingMetrics`] measures how far the plant is from the reference. [`LimitMetrics`]
//! counts the samples that break per-axis [`AxisLimits`], such as an arm's joint limits, and by
//! how far: it judges a reference as readily as the plant that follows it. For vehicles,
//! [`CrossTrackMetrics`] measures how far a vehicle is off its path and [`WaypointTimes`] when it
//! reached each waypoint of a mission.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{GuidanceError, Setpoint};
//! use orientate_examples::metrics::{AxisLimits, LimitMetrics, TrackingMetrics};
//!
//! let mut tracking = TrackingMetrics::new();
//! tracking.record(&Vector2::new(0.0, 0.0), &Vector2::new(3.0, 4.0))?;
//! assert_eq!(tracking.max_error(), Some(5.0));
//!
//! let limits = AxisLimits::new(Vector2::repeat(-1.0), Vector2::repeat(1.0), Vector2::repeat(2.0), Vector2::repeat(5.0))?;
//! let mut joints = LimitMetrics::new(limits);
//! joints.record(&Setpoint::new(Vector2::new(1.5, 0.0), Vector2::new(0.0, 2.5), Vector2::zeros()))?;
//! assert_eq!(joints.violations(), 1);
//! assert_eq!((joints.worst_position_excess(), joints.worst_velocity_excess()), (0.5, 0.5));
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, SVector};
use orientate::{GuidanceError, Progress, Setpoint};

/// Running tracking-error statistics: RMS and maximum of $\lVert q_d - q \rVert$.
///
/// ```math
/// e_{\text{rms}} = \sqrt{ \frac{1}{K} \sum_{k=1}^{K} \lVert q_{d,k} - q_k \rVert^2 },
/// \qquad
/// e_{\max} = \max_k \lVert q_{d,k} - q_k \rVert
/// ```
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::GuidanceError;
/// use orientate_examples::metrics::TrackingMetrics;
///
/// let mut metrics = TrackingMetrics::new();
/// metrics.record(&Vector1::new(1.0), &Vector1::new(0.0))?;
/// metrics.record(&Vector1::new(1.0), &Vector1::new(1.0))?;
/// assert_eq!(metrics.samples(), 2);
/// assert_eq!(metrics.rms_error(), Some(0.5_f64.sqrt()));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackingMetrics<T: RealField + Copy> {
    sum_of_squares: T,
    max_error: T,
    samples: u32,
}

impl<T: RealField + Copy> Default for TrackingMetrics<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RealField + Copy> TrackingMetrics<T> {
    /// Creates empty metrics.
    ///
    /// # Returns
    ///
    /// Metrics with no samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::metrics::TrackingMetrics;
    ///
    /// assert_eq!(TrackingMetrics::<f64>::new().rms_error(), None);
    /// ```
    pub fn new() -> Self {
        Self {
            sum_of_squares: T::zero(),
            max_error: T::zero(),
            samples: 0,
        }
    }

    /// Records one sample of the tracking error.
    ///
    /// ```math
    /// e_k = \lVert q_{d,k} - q_k \rVert, \qquad
    /// \textstyle\sum e^2 \leftarrow \sum e^2 + e_k^2, \qquad
    /// e_{\max} \leftarrow \max(e_{\max}, e_k)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `reference` - The reference configuration $q_{d,k}$.
    /// * `actual` - The plant's configuration $q_k$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the sample is recorded.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either configuration contains a NaN or $\pm\infty$, or if
    /// $e_k$ or the running sum of squares overflows; the metrics are unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::TrackingMetrics;
    ///
    /// let mut metrics = TrackingMetrics::new();
    /// let result = metrics.record(&Vector1::new(f64::NAN), &Vector1::new(0.0));
    /// assert_eq!(result, Err(GuidanceError::NonFinite));
    /// assert_eq!(metrics.samples(), 0);
    /// ```
    pub fn record<const N: usize>(
        &mut self,
        reference: &SVector<T, N>,
        actual: &SVector<T, N>,
    ) -> Result<(), GuidanceError> {
        let error = (reference - actual).norm();
        let sum_of_squares = self.sum_of_squares + error * error;
        if !sum_of_squares.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        self.sum_of_squares = sum_of_squares;
        self.max_error = self.max_error.max(error);
        self.samples = self.samples.saturating_add(1);
        Ok(())
    }

    /// The number of recorded samples.
    ///
    /// # Returns
    ///
    /// The sample count $K$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::metrics::TrackingMetrics;
    ///
    /// assert_eq!(TrackingMetrics::<f32>::new().samples(), 0);
    /// ```
    pub const fn samples(&self) -> u32 {
        self.samples
    }

    /// The root-mean-square tracking error.
    ///
    /// # Returns
    ///
    /// $e_{\text{rms}}$, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::TrackingMetrics;
    ///
    /// let mut metrics = TrackingMetrics::new();
    /// metrics.record(&Vector1::new(2.0), &Vector1::new(0.0))?;
    /// assert_eq!(metrics.rms_error(), Some(2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn rms_error(&self) -> Option<T> {
        let samples = T::from_u32(self.samples).filter(|count| *count > T::zero())?;
        Some((self.sum_of_squares / samples).sqrt())
    }

    /// The largest tracking error seen.
    ///
    /// # Returns
    ///
    /// $e_{\max}$, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::TrackingMetrics;
    ///
    /// let mut metrics = TrackingMetrics::new();
    /// metrics.record(&Vector1::new(-3.0), &Vector1::new(0.0))?;
    /// assert_eq!(metrics.max_error(), Some(3.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn max_error(&self) -> Option<T> {
        (self.samples > 0).then_some(self.max_error)
    }
}

/// Per-axis limits: a position range, and bounds on the speed and acceleration of each axis.
///
/// For an arm these are the joint limits: the range of each joint and the speed and
/// acceleration its actuator can deliver.
///
/// # Invariant
///
/// Every bound is finite, $q_{\min,j} \le q_{\max,j}$ on every axis, and every velocity and
/// acceleration bound is $> 0$.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::metrics::AxisLimits;
///
/// let limits = AxisLimits::new(
///     Vector2::new(-2.5, -2.6),
///     Vector2::new(2.5, 2.6),
///     Vector2::new(2.0, 2.5),
///     Vector2::new(6.0, 8.0),
/// )?;
/// assert_eq!(limits.max_velocity(), &Vector2::new(2.0, 2.5));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisLimits<T: RealField + Copy, const N: usize> {
    lower: SVector<T, N>,
    upper: SVector<T, N>,
    max_velocity: SVector<T, N>,
    max_acceleration: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> AxisLimits<T, N> {
    /// Creates checked per-axis limits.
    ///
    /// # Arguments
    ///
    /// * `lower` - The lowest position of each axis, $q_{\min}$.
    /// * `upper` - The highest position of each axis, $q_{\max} \ge q_{\min}$.
    /// * `max_velocity` - The largest speed of each axis, $\dot{q}_{\max} > 0$.
    /// * `max_acceleration` - The largest acceleration of each axis, $\ddot{q}_{\max} > 0$.
    ///
    /// # Returns
    ///
    /// The limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any bound is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a lower bound is above its upper bound or a
    /// velocity or acceleration bound is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::AxisLimits;
    ///
    /// let (one, two) = (Vector1::new(1.0), Vector1::new(2.0));
    /// assert!(AxisLimits::new(one, two, one, one).is_ok());
    /// assert_eq!(AxisLimits::new(two, one, one, one), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(AxisLimits::new(one, two, Vector1::new(0.0), one), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(AxisLimits::new(one, two, one, Vector1::new(f64::NAN)), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(
        lower: SVector<T, N>,
        upper: SVector<T, N>,
        max_velocity: SVector<T, N>,
        max_acceleration: SVector<T, N>,
    ) -> Result<Self, GuidanceError> {
        let bounds = [&lower, &upper, &max_velocity, &max_acceleration];
        if !bounds.iter().all(|bound| bound.iter().all(ComplexField::is_finite)) {
            return Err(GuidanceError::NonFinite);
        }
        let ordered = lower.iter().zip(upper.iter()).all(|(low, high)| low <= high);
        let positive = max_velocity
            .iter()
            .chain(max_acceleration.iter())
            .all(|bound| *bound > T::zero());
        if !ordered || !positive {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            lower,
            upper,
            max_velocity,
            max_acceleration,
        })
    }

    /// The lowest position of each axis.
    ///
    /// # Returns
    ///
    /// $q_{\min}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::AxisLimits;
    ///
    /// let one = Vector1::new(1.0);
    /// assert_eq!(AxisLimits::new(-one, one, one, one)?.lower(), &-one);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn lower(&self) -> &SVector<T, N> {
        &self.lower
    }

    /// The highest position of each axis.
    ///
    /// # Returns
    ///
    /// $q_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::AxisLimits;
    ///
    /// let one = Vector1::new(1.0);
    /// assert_eq!(AxisLimits::new(-one, one, one, one)?.upper(), &one);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn upper(&self) -> &SVector<T, N> {
        &self.upper
    }

    /// The largest speed of each axis.
    ///
    /// # Returns
    ///
    /// $\dot{q}_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::AxisLimits;
    ///
    /// let one = Vector1::new(1.0);
    /// assert_eq!(AxisLimits::new(-one, one, one * 3.0, one)?.max_velocity(), &Vector1::new(3.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_velocity(&self) -> &SVector<T, N> {
        &self.max_velocity
    }

    /// The largest acceleration of each axis.
    ///
    /// # Returns
    ///
    /// $\ddot{q}_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::AxisLimits;
    ///
    /// let one = Vector1::new(1.0);
    /// assert_eq!(AxisLimits::new(-one, one, one, one * 4.0)?.max_acceleration(), &Vector1::new(4.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_acceleration(&self) -> &SVector<T, N> {
        &self.max_acceleration
    }
}

/// Running counts of the samples that break per-axis limits, and the worst excess of each kind.
///
/// A sample is a [`Setpoint`]: a reference straight from a guidance law, or the plant's
/// position, velocity and commanded acceleration. Its excesses beyond the limits are
///
/// ```math
/// \begin{aligned}
/// e_q &= \max_j \max\left( q_{\min,j} - q_j,\; q_j - q_{\max,j},\; 0 \right), \\
/// e_{\dot{q}} &= \max_j \max\left( |\dot{q}_j| - \dot{q}_{\max,j},\; 0 \right), \\
/// e_{\ddot{q}} &= \max_j \max\left( |\ddot{q}_j| - \ddot{q}_{\max,j},\; 0 \right),
/// \end{aligned}
/// ```
///
/// and it is a violation if any of them is $> 0$. A value exactly on a bound is within it.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{GuidanceError, Setpoint};
/// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
///
/// let one = Vector1::new(1.0);
/// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
/// metrics.record(&Setpoint::hold(one))?;
/// metrics.record(&Setpoint::new(one, Vector1::new(0.5), Vector1::new(-3.0)))?;
/// assert_eq!((metrics.samples(), metrics.violations()), (2, 1));
/// assert_eq!(metrics.worst_acceleration_excess(), 2.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitMetrics<T: RealField + Copy, const N: usize> {
    limits: AxisLimits<T, N>,
    samples: u32,
    violations: u32,
    worst_position_excess: T,
    worst_velocity_excess: T,
    worst_acceleration_excess: T,
}

impl<T: RealField + Copy, const N: usize> LimitMetrics<T, N> {
    /// Creates empty metrics against a set of limits.
    ///
    /// # Arguments
    ///
    /// * `limits` - The per-axis limits to check every sample against.
    ///
    /// # Returns
    ///
    /// Metrics with no samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// assert_eq!((metrics.samples(), metrics.violations()), (0, 0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(limits: AxisLimits<T, N>) -> Self {
        Self {
            limits,
            samples: 0,
            violations: 0,
            worst_position_excess: T::zero(),
            worst_velocity_excess: T::zero(),
            worst_acceleration_excess: T::zero(),
        }
    }

    /// Checks one sample against the limits.
    ///
    /// # Arguments
    ///
    /// * `sample` - A position, velocity and acceleration, as a [`Setpoint`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once the sample is recorded.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `sample` contains a NaN or $\pm\infty$; the metrics are
    /// unchanged. A finite sample so far outside its range that the excess overflows is still
    /// counted as a violation, with an excess of $+\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint};
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// metrics.record(&Setpoint::hold(Vector1::new(-1.25)))?;
    /// assert_eq!(metrics.worst_position_excess(), 0.25);
    /// assert_eq!(metrics.record(&Setpoint::hold(Vector1::new(f64::NAN))), Err(GuidanceError::NonFinite));
    /// assert_eq!(metrics.samples(), 1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn record(&mut self, sample: &Setpoint<SVector<T, N>>) -> Result<(), GuidanceError> {
        if !sample.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let position_excess = sample
            .position
            .iter()
            .zip(self.limits.lower.iter().zip(self.limits.upper.iter()))
            .fold(T::zero(), |worst, (position, (lower, upper))| {
                worst.max(*lower - *position).max(*position - *upper)
            });
        let velocity_excess = magnitude_excess(&sample.velocity, &self.limits.max_velocity);
        let acceleration_excess = magnitude_excess(&sample.acceleration, &self.limits.max_acceleration);
        // Every input is finite, so an excess can't be NaN; one that overflows is $+\infty$, the
        // worst breach there is, and is recorded as such.
        let excesses = [position_excess, velocity_excess, acceleration_excess];
        self.samples = self.samples.saturating_add(1);
        if excesses.iter().any(|excess| *excess > T::zero()) {
            self.violations = self.violations.saturating_add(1);
        }
        self.worst_position_excess = self.worst_position_excess.max(position_excess);
        self.worst_velocity_excess = self.worst_velocity_excess.max(velocity_excess);
        self.worst_acceleration_excess = self.worst_acceleration_excess.max(acceleration_excess);
        Ok(())
    }

    /// The limits every sample is checked against.
    ///
    /// # Returns
    ///
    /// The limits given to [`LimitMetrics::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let limits = AxisLimits::new(-one, one, one, one)?;
    /// assert_eq!(LimitMetrics::new(limits).limits(), &limits);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn limits(&self) -> &AxisLimits<T, N> {
        &self.limits
    }

    /// The number of recorded samples.
    ///
    /// # Returns
    ///
    /// The sample count.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint};
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// metrics.record(&Setpoint::hold(one))?;
    /// assert_eq!(metrics.samples(), 1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn samples(&self) -> u32 {
        self.samples
    }

    /// The number of samples that broke at least one limit.
    ///
    /// # Returns
    ///
    /// The count of samples with $e_q$, $e_{\dot{q}}$ or $e_{\ddot{q}}$ $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint};
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// metrics.record(&Setpoint::new(one, one * 2.0, one * 2.0))?;
    /// assert_eq!(metrics.violations(), 1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn violations(&self) -> u32 {
        self.violations
    }

    /// The farthest any sample went outside a position range.
    ///
    /// # Returns
    ///
    /// The largest $e_q$ recorded, or zero if every position was within range.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint};
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// metrics.record(&Setpoint::hold(Vector1::new(1.5)))?;
    /// assert_eq!(metrics.worst_position_excess(), 0.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn worst_position_excess(&self) -> T {
        self.worst_position_excess
    }

    /// The most any sample's speed exceeded its bound.
    ///
    /// # Returns
    ///
    /// The largest $e_{\dot{q}}$ recorded, or zero if every speed was within its bound.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint};
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// metrics.record(&Setpoint::new(one, Vector1::new(-1.75), Vector1::zeros()))?;
    /// assert_eq!(metrics.worst_velocity_excess(), 0.75);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn worst_velocity_excess(&self) -> T {
        self.worst_velocity_excess
    }

    /// The most any sample's acceleration exceeded its bound.
    ///
    /// # Returns
    ///
    /// The largest $e_{\ddot{q}}$ recorded, or zero if every acceleration was within its bound.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint};
    /// use orientate_examples::metrics::{AxisLimits, LimitMetrics};
    ///
    /// let one = Vector1::new(1.0);
    /// let mut metrics = LimitMetrics::new(AxisLimits::new(-one, one, one, one)?);
    /// metrics.record(&Setpoint::new(one, Vector1::zeros(), Vector1::new(1.5)))?;
    /// assert_eq!(metrics.worst_acceleration_excess(), 0.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn worst_acceleration_excess(&self) -> T {
        self.worst_acceleration_excess
    }
}

/// The largest amount by which any $|v_j|$ exceeds its bound $b_j$, or zero if none does.
fn magnitude_excess<T: RealField + Copy, const N: usize>(values: &SVector<T, N>, bounds: &SVector<T, N>) -> T {
    values
        .iter()
        .zip(bounds.iter())
        .fold(T::zero(), |worst, (value, bound)| worst.max(value.abs() - *bound))
}

/// Running cross-track statistics for a vehicle on a path: RMS, maximum and latest error.
///
/// ```math
/// e_{\text{rms}} = \sqrt{ \frac{1}{K} \sum_{k=1}^{K} e_k^2 },
/// \qquad
/// |e|_{\max} = \max_k |e_k|
/// ```
///
/// with $e_k$ the signed cross-track error, as
/// [`PathState::cross_track_error`](orientate::vehicle::path::PathState::cross_track_error)
/// gives it.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate_examples::metrics::CrossTrackMetrics;
///
/// let mut metrics = CrossTrackMetrics::new();
/// metrics.record(-3.0)?;
/// metrics.record(1.0)?;
/// assert_eq!(metrics.max_error(), Some(3.0));
/// assert_eq!(metrics.last_error(), Some(1.0));
/// assert_eq!(metrics.rms_error(), Some(5.0_f64.sqrt()));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossTrackMetrics<T: RealField + Copy> {
    sum_of_squares: T,
    max_error: T,
    last_error: T,
    samples: u32,
}

impl<T: RealField + Copy> Default for CrossTrackMetrics<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RealField + Copy> CrossTrackMetrics<T> {
    /// Creates empty metrics.
    ///
    /// # Returns
    ///
    /// Metrics with no samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::metrics::CrossTrackMetrics;
    ///
    /// assert_eq!(CrossTrackMetrics::<f64>::new().max_error(), None);
    /// ```
    pub fn new() -> Self {
        Self {
            sum_of_squares: T::zero(),
            max_error: T::zero(),
            last_error: T::zero(),
            samples: 0,
        }
    }

    /// Records one sample of the cross-track error.
    ///
    /// ```math
    /// \textstyle\sum e^2 \leftarrow \sum e^2 + e_k^2, \qquad
    /// |e|_{\max} \leftarrow \max(|e|_{\max}, |e_k|)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `cross_track_error` - The signed cross-track error $e_k$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the sample is recorded.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if $e_k$ is a NaN or $\pm\infty$, or if the running sum of
    /// squares overflows; the metrics are unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::CrossTrackMetrics;
    ///
    /// let mut metrics = CrossTrackMetrics::new();
    /// assert_eq!(metrics.record(f64::NAN), Err(GuidanceError::NonFinite));
    /// assert_eq!(metrics.samples(), 0);
    /// ```
    pub fn record(&mut self, cross_track_error: T) -> Result<(), GuidanceError> {
        let sum_of_squares = self.sum_of_squares + cross_track_error * cross_track_error;
        if !cross_track_error.is_finite() || !sum_of_squares.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        self.sum_of_squares = sum_of_squares;
        self.max_error = self.max_error.max(cross_track_error.abs());
        self.last_error = cross_track_error;
        self.samples = self.samples.saturating_add(1);
        Ok(())
    }

    /// The number of recorded samples.
    ///
    /// # Returns
    ///
    /// The sample count $K$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::metrics::CrossTrackMetrics;
    ///
    /// assert_eq!(CrossTrackMetrics::<f32>::new().samples(), 0);
    /// ```
    pub const fn samples(&self) -> u32 {
        self.samples
    }

    /// The root-mean-square cross-track error.
    ///
    /// # Returns
    ///
    /// $e_{\text{rms}}$, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::CrossTrackMetrics;
    ///
    /// let mut metrics = CrossTrackMetrics::new();
    /// metrics.record(-2.0)?;
    /// assert_eq!(metrics.rms_error(), Some(2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn rms_error(&self) -> Option<T> {
        let samples = T::from_u32(self.samples).filter(|count| *count > T::zero())?;
        Some((self.sum_of_squares / samples).sqrt())
    }

    /// The largest cross-track error seen, either side of the path.
    ///
    /// # Returns
    ///
    /// $|e|_{\max}$, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::CrossTrackMetrics;
    ///
    /// let mut metrics = CrossTrackMetrics::new();
    /// metrics.record(-4.0)?;
    /// metrics.record(2.0)?;
    /// assert_eq!(metrics.max_error(), Some(4.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn max_error(&self) -> Option<T> {
        (self.samples > 0).then_some(self.max_error)
    }

    /// The latest cross-track error, with its sign.
    ///
    /// # Returns
    ///
    /// The last $e_k$ recorded, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate_examples::metrics::CrossTrackMetrics;
    ///
    /// let mut metrics = CrossTrackMetrics::new();
    /// metrics.record(-0.5)?;
    /// assert_eq!(metrics.last_error(), Some(-0.5));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn last_error(&self) -> Option<T> {
        (self.samples > 0).then_some(self.last_error)
    }
}

/// The time at which each waypoint of a mission was first reached.
///
/// It reads a [`Sequencer`](orientate::Sequencer)'s [`Progress`] after each update: waypoints
/// before the leg being moved along have been reached, a held waypoint has been reached, and a
/// complete mission has reached them all. Waypoints passed in the same update share its time.
/// An aborted mission reaches nothing more.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{Guidance, GuidanceError, Mission, Sequencer, SwitchingRule, Waypoint};
/// use orientate_examples::metrics::WaypointTimes;
///
/// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[
///     Waypoint::new(Vector1::new(1.0), 0.1)?,
///     Waypoint::new(Vector1::new(2.0), 0.1)?,
/// ])?;
/// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
/// let mut times = WaypointTimes::new(mission.len());
/// for (time, position) in [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (3.0, 1.5), (4.0, 2.0)] {
///     times.record(time, &sequencer.update(&Vector1::new(position), 1.0)?)?;
/// }
/// assert_eq!(times.times(), &[2.0, 4.0]);
/// assert!(times.is_complete());
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaypointTimes<T: RealField + Copy> {
    waypoint_count: usize,
    times: Vec<T>,
}

impl<T: RealField + Copy> WaypointTimes<T> {
    /// Creates a record for a mission with nothing reached yet.
    ///
    /// # Arguments
    ///
    /// * `waypoint_count` - The number of waypoints in the mission.
    ///
    /// # Returns
    ///
    /// The record, empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::metrics::WaypointTimes;
    ///
    /// assert_eq!(WaypointTimes::<f64>::new(3).times().len(), 0);
    /// ```
    pub fn new(waypoint_count: usize) -> Self {
        Self {
            waypoint_count,
            times: Vec::with_capacity(waypoint_count),
        }
    }

    /// Records the progress after one update.
    ///
    /// # Arguments
    ///
    /// * `time` - The time of the update, in seconds.
    /// * `progress` - The sequencer's progress after it.
    ///
    /// # Returns
    ///
    /// `Ok(())` once every waypoint newly reached has its time.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `time` is a NaN or $\pm\infty$; the record is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Progress, Waypoint};
    /// use orientate_examples::metrics::WaypointTimes;
    ///
    /// let mut times = WaypointTimes::new(4);
    /// let waypoint = Waypoint::new(Vector2::new(5.0, 0.0), 1.0)?;
    /// // Moving toward waypoint 2: waypoints 0 and 1 are behind.
    /// times.record(7.5, &Progress::Moving { index: 2, start: Vector2::zeros(), waypoint })?;
    /// assert_eq!(times.times(), &[7.5, 7.5]);
    /// assert_eq!(times.record(f64::NAN, &Progress::Complete { waypoint }), Err(GuidanceError::NonFinite));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn record<const N: usize>(&mut self, time: T, progress: &Progress<SVector<T, N>>) -> Result<(), GuidanceError> {
        if !time.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let reached = match progress {
            Progress::Moving { index, .. } => *index,
            Progress::Holding { index, .. } => index.saturating_add(1),
            Progress::Complete { .. } => self.waypoint_count,
            Progress::Aborted { .. } => self.times.len(),
        };
        while self.times.len() < reached.min(self.waypoint_count) {
            self.times.push(time);
        }
        Ok(())
    }

    /// The times at which the waypoints reached so far were first reached.
    ///
    /// # Returns
    ///
    /// One time per waypoint reached, in mission order.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Progress, Waypoint};
    /// use orientate_examples::metrics::WaypointTimes;
    ///
    /// let mut times = WaypointTimes::new(2);
    /// let waypoint = Waypoint::new(Vector1::new(1.0), 0.5)?;
    /// times.record(3.0, &Progress::Holding { index: 0, waypoint, elapsed: 0.0 })?;
    /// assert_eq!(times.times(), &[3.0]);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn times(&self) -> &[T] {
        &self.times
    }

    /// Whether every waypoint has been reached.
    ///
    /// # Returns
    ///
    /// `true` once each waypoint has a time.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::metrics::WaypointTimes;
    ///
    /// assert!(WaypointTimes::<f64>::new(0).is_complete());
    /// assert!(!WaypointTimes::<f64>::new(1).is_complete());
    /// ```
    pub const fn is_complete(&self) -> bool {
        self.times.len() == self.waypoint_count
    }
}

#[cfg(test)]
mod tests {
    use super::{AxisLimits, CrossTrackMetrics, LimitMetrics, TrackingMetrics, WaypointTimes};
    use nalgebra::{Vector1, Vector2};
    use orientate::{GuidanceError, Progress, Setpoint, Waypoint};

    #[test]
    fn overflow_is_refused_and_leaves_metrics_unchanged() {
        let mut metrics = TrackingMetrics::new();
        // e = 1.5e19, so e^2 = 2.25e38 fits in f32 once but not twice.
        metrics.record(&Vector1::new(1.5e19_f32), &Vector1::new(0.0)).unwrap();
        let before = metrics;
        assert_eq!(
            metrics.record(&Vector1::new(1.5e19), &Vector1::new(0.0)),
            Err(GuidanceError::NonFinite)
        );
        // The difference itself overflows.
        assert_eq!(
            metrics.record(&Vector1::new(3e38), &Vector1::new(-3e38)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(metrics, before);
        assert_eq!(metrics.max_error(), Some(1.5e19));
    }

    fn joint_limits() -> AxisLimits<f64, 2> {
        AxisLimits::new(
            Vector2::new(-2.0, -1.0),
            Vector2::new(2.0, 1.0),
            Vector2::new(1.0, 2.0),
            Vector2::new(3.0, 4.0),
        )
        .unwrap()
    }

    #[test]
    fn excesses_are_per_axis_and_bounds_are_inclusive() {
        let mut metrics = LimitMetrics::new(joint_limits());
        // Exactly on every bound: within the limits.
        let on_bounds = Setpoint::new(
            Vector2::new(-2.0, 1.0),
            Vector2::new(1.0, -2.0),
            Vector2::new(-3.0, 4.0),
        );
        metrics.record(&on_bounds).unwrap();
        assert_eq!((metrics.samples(), metrics.violations()), (1, 0));
        // Axis 0 within, axis 1 out on every count: the excess is axis 1's.
        let elbow_out = Setpoint::new(
            Vector2::new(0.0, -1.5),
            Vector2::new(0.5, 2.25),
            Vector2::new(0.0, -4.5),
        );
        metrics.record(&elbow_out).unwrap();
        // A smaller excess later doesn't lower the worst.
        let slightly_out = Setpoint::new(Vector2::new(2.1, 0.0), Vector2::zeros(), Vector2::zeros());
        metrics.record(&slightly_out).unwrap();
        assert_eq!((metrics.samples(), metrics.violations()), (3, 2));
        assert_eq!(metrics.worst_position_excess(), 0.5);
        assert_eq!(metrics.worst_velocity_excess(), 0.25);
        assert_eq!(metrics.worst_acceleration_excess(), 0.5);
        assert_eq!(metrics.limits(), &joint_limits());
    }

    #[test]
    fn non_finite_samples_change_nothing_and_overflowing_excesses_count() {
        let limits = AxisLimits::new(
            Vector1::new(-3e38_f32),
            Vector1::new(3e38),
            Vector1::new(1.0),
            Vector1::new(1.0),
        )
        .unwrap();
        let mut metrics = LimitMetrics::new(limits);
        metrics.record(&Setpoint::hold(Vector1::new(0.0))).unwrap();
        let before = metrics;
        let far = Setpoint::new(Vector1::new(0.0), Vector1::new(-3e38), Vector1::zeros());
        assert_eq!(metrics.record(&far), Ok(()));
        let after_far = metrics;
        for sample in [
            Setpoint::hold(Vector1::new(f32::NAN)),
            Setpoint::new(Vector1::new(0.0), Vector1::new(f32::INFINITY), Vector1::zeros()),
        ] {
            assert_eq!(metrics.record(&sample), Err(GuidanceError::NonFinite));
            assert_eq!(metrics, after_far);
        }
        assert_ne!(before, after_far);
        // q_min - q overflows: a position of -3e38 against a lower bound of 3e38.
        let lowest = AxisLimits::new(
            Vector1::new(3e38_f32),
            Vector1::new(3e38),
            Vector1::new(1.0),
            Vector1::new(1.0),
        )
        .unwrap();
        let mut metrics = LimitMetrics::new(lowest);
        assert_eq!(metrics.record(&Setpoint::hold(Vector1::new(-3e38))), Ok(()));
        assert_eq!((metrics.samples(), metrics.violations()), (1, 1));
        assert_eq!(metrics.worst_position_excess(), f32::INFINITY);
    }

    #[test]
    fn limits_reject_bad_bounds() {
        let one = Vector2::repeat(1.0);
        let cases = [
            (
                AxisLimits::new(Vector2::new(0.0, 2.0), one, one, one),
                GuidanceError::InvalidParameter,
            ),
            (
                AxisLimits::new(-one, one, Vector2::new(1.0, -1.0), one),
                GuidanceError::InvalidParameter,
            ),
            (
                AxisLimits::new(-one, one, one, Vector2::zeros()),
                GuidanceError::InvalidParameter,
            ),
            (
                AxisLimits::new(-one, Vector2::new(f64::INFINITY, 1.0), one, one),
                GuidanceError::NonFinite,
            ),
            (
                AxisLimits::new(Vector2::new(f64::NAN, 0.0), one, one, one),
                GuidanceError::NonFinite,
            ),
        ];
        for (result, expected) in cases {
            assert_eq!(result, Err(expected));
        }
        let point = AxisLimits::new(one, one, one, one).unwrap();
        assert_eq!(point.lower(), point.upper());
    }

    #[test]
    fn cross_track_metrics_refuse_overflow_and_keep_the_sign() {
        let mut metrics = CrossTrackMetrics::new();
        metrics.record(1e154).unwrap();
        let before = metrics;
        assert_eq!(metrics.record(1e154), Err(GuidanceError::NonFinite));
        assert_eq!(metrics.record(f64::INFINITY), Err(GuidanceError::NonFinite));
        assert_eq!(metrics, before);
        let mut signed = CrossTrackMetrics::default();
        signed.record(2.0).unwrap();
        signed.record(-1.0).unwrap();
        assert_eq!(
            (signed.samples(), signed.max_error(), signed.last_error()),
            (2, Some(2.0), Some(-1.0))
        );
        assert_eq!(CrossTrackMetrics::<f64>::new().rms_error(), None);
        assert_eq!(CrossTrackMetrics::<f64>::new().last_error(), None);
    }

    #[test]
    fn waypoint_times_fill_in_order_and_ignore_aborts() {
        let waypoint = Waypoint::new(Vector2::new(1.0, 1.0), 0.5).unwrap();
        let mut times = WaypointTimes::new(3);
        times
            .record(
                1.0,
                &Progress::Moving {
                    index: 0,
                    start: Vector2::zeros(),
                    waypoint,
                },
            )
            .unwrap();
        assert_eq!(times.times().len(), 0);
        times
            .record(
                2.0,
                &Progress::Holding {
                    index: 0,
                    waypoint,
                    elapsed: 0.0,
                },
            )
            .unwrap();
        // A sequencer restarted from leg 0 doesn't unreach anything.
        times
            .record(
                3.0,
                &Progress::Moving {
                    index: 0,
                    start: Vector2::zeros(),
                    waypoint,
                },
            )
            .unwrap();
        times
            .record(
                4.0,
                &Progress::Aborted {
                    configuration: Vector2::zeros(),
                },
            )
            .unwrap();
        assert_eq!(times.times(), &[2.0]);
        // An index past the mission is capped at its length.
        times
            .record(
                5.0,
                &Progress::Holding {
                    index: 9,
                    waypoint,
                    elapsed: 0.0,
                },
            )
            .unwrap();
        assert_eq!(times.times(), &[2.0, 5.0, 5.0]);
        assert!(times.is_complete());
        let before = times.clone();
        assert_eq!(
            times.record(f64::INFINITY, &Progress::Complete { waypoint }),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(times, before);
    }
}
