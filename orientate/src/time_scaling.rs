//! Time scalings: how fast to move along a path, independent of the path.
//!
//! A time scaling maps time $t \in [0, T]$ to a path parameter $s(t) \in [0, 1]$, rest to rest:
//! $s(0) = 0$, $s(T) = 1$, $\dot{s}(0) = \dot{s}(T) = 0$. A path $q(s)$ in any state space then
//! moves as $q(s(t))$, with $\dot{q} = q'(s) \dot{s}$ and
//! $\ddot{q} = q''(s) \dot{s}^2 + q'(s) \ddot{s}$. Because $s$ is a scalar, one scaling drives
//! every axis together, so all axes start and finish at the same time.
//!
//! Outside $[0, T]$ a scaling holds its boundary: $s = 0$ before the start and $s = 1$ after the
//! end, at rest.
//!
//! # Examples
//!
//! ```
//! use orientate::GuidanceError;
//! use orientate::time_scaling::{MinimumJerk, TimeScaling};
//!
//! let scaling = MinimumJerk::new(2.0)?;
//! assert_eq!(scaling.sample(1.0)?.value, 0.5);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::RealField;

use crate::GuidanceError;
use crate::validate::{finite, positive};

/// The path parameter and its first two time derivatives at one instant.
///
/// # Examples
///
/// ```
/// use orientate::time_scaling::TimeScalingSample;
///
/// let sample = TimeScalingSample { value: 1.0, rate: 0.0, acceleration: 0.0 };
/// assert_eq!(sample.value, 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeScalingSample<T: RealField + Copy> {
    /// The path parameter $s \in [0, 1]$.
    pub value: T,
    /// Its rate $\dot{s}$, in $1/\text{s}$.
    pub rate: T,
    /// Its acceleration $\ddot{s}$, in $1/\text{s}^2$.
    pub acceleration: T,
}

impl<T: RealField + Copy> TimeScalingSample<T> {
    fn at_rest(value: T) -> Self {
        Self {
            value,
            rate: T::zero(),
            acceleration: T::zero(),
        }
    }
}

/// A rest-to-rest time scaling $s(t)$ from 0 to 1 over a finite duration.
///
/// # For implementors
///
/// `sample` returns [`GuidanceError::NonFinite`] for a non-finite time, holds $s = 0$ for
/// $t < 0$ and $s = 1$ for $t > T$ at rest, and returns finite values everywhere else.
/// `peak_rate` and `peak_acceleration` bound $|\dot{s}|$ and $|\ddot{s}|$ over every $t$:
/// segments rely on them to guarantee finite setpoints and to meet per-axis limits.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::time_scaling::{TimeScaling, Trapezoidal};
///
/// let scaling = Trapezoidal::new(1.0, 2.0)?;
/// assert_eq!(scaling.sample(scaling.duration())?.value, 1.0);
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait TimeScaling {
    /// The real scalar, `f32` or `f64`.
    type Scalar: RealField + Copy;

    /// The time to go from $s = 0$ to $s = 1$.
    ///
    /// # Returns
    ///
    /// The duration $T > 0$, in seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::{MinimumJerk, TimeScaling};
    ///
    /// assert_eq!(MinimumJerk::new(3.0)?.duration(), 3.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn duration(&self) -> Self::Scalar;

    /// The largest rate the scaling reaches.
    ///
    /// # Returns
    ///
    /// $\dot{s}_{\text{peak}} \ge \max_t |\dot{s}(t)|$, finite and $\ge 0$, in $1/\text{s}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::{TimeScaling, Trapezoidal};
    ///
    /// // A trapezoid that cruises at its rate limit.
    /// assert_eq!(Trapezoidal::new(0.5, 1.0)?.peak_rate(), 0.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn peak_rate(&self) -> Self::Scalar;

    /// The largest acceleration magnitude the scaling reaches.
    ///
    /// # Returns
    ///
    /// $\ddot{s}_{\text{peak}} \ge \max_t |\ddot{s}(t)|$, finite and $\ge 0$, in
    /// $1/\text{s}^2$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::{TimeScaling, Trapezoidal};
    ///
    /// assert_eq!(Trapezoidal::new(0.5, 1.0)?.peak_acceleration(), 1.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn peak_acceleration(&self) -> Self::Scalar;

    /// Evaluates the scaling at a time.
    ///
    /// # Arguments
    ///
    /// * `time` - The time $t$ since the start, in seconds.
    ///
    /// # Returns
    ///
    /// $s(t)$, $\dot{s}(t)$ and $\ddot{s}(t)$, held at the boundary outside $[0, T]$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `time` is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::{MinimumJerk, TimeScaling};
    ///
    /// let scaling = MinimumJerk::new(1.0)?;
    /// assert_eq!(scaling.sample(-1.0)?.value, 0.0);
    /// assert_eq!(scaling.sample(f64::NAN), Err(GuidanceError::NonFinite));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn sample(&self, time: Self::Scalar) -> Result<TimeScalingSample<Self::Scalar>, GuidanceError>;
}

/// Converts an `f64` constant to the scalar type.
pub(crate) fn constant<T: RealField + Copy>(value: f64) -> T {
    nalgebra::convert(value)
}

/// The minimum-jerk peak acceleration times the squared duration, $\ddot{s}_{\max} T^2 = 10\sqrt{3}/3$.
fn minimum_jerk_peak_acceleration_coefficient<T: RealField + Copy>() -> T {
    constant::<T>(10.0) * constant::<T>(3.0).sqrt() / constant::<T>(3.0)
}

/// The minimum-jerk (quintic) time scaling.
///
/// With $\tau = t / T$:
///
/// ```math
/// s = 10\tau^3 - 15\tau^4 + 6\tau^5, \qquad
/// \dot{s} = \frac{30\tau^2 - 60\tau^3 + 30\tau^4}{T}, \qquad
/// \ddot{s} = \frac{60\tau - 180\tau^2 + 120\tau^3}{T^2}
/// ```
///
/// It minimizes $\int_0^T \dddot{s}^2 dt$ for rest-to-rest motion with zero boundary
/// acceleration. The peaks are $\dot{s}_{\max} = \tfrac{15}{8T}$ and
/// $\ddot{s}_{\max} = \tfrac{10\sqrt{3}}{3T^2}$.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::time_scaling::{MinimumJerk, TimeScaling};
///
/// let scaling = MinimumJerk::new(2.0)?;
/// assert_eq!(scaling.sample(2.0)?.value, 1.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinimumJerk<T: RealField + Copy> {
    duration: T,
}

impl<T: RealField + Copy> MinimumJerk<T> {
    /// Creates a scaling with a given duration.
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration $T > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// The scaling.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `duration` is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not $> 0$ or is so short that the peak
    /// acceleration $\ddot{s}_{\max} = 10\sqrt{3} / (3T^2)$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::MinimumJerk;
    ///
    /// assert_eq!(MinimumJerk::new(0.0), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(duration: T) -> Result<Self, GuidanceError> {
        let duration = positive(duration)?;
        let peak_acceleration = minimum_jerk_peak_acceleration_coefficient::<T>() / (duration * duration);
        if !peak_acceleration.is_finite() {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self { duration })
    }

    /// Creates the fastest scaling within rate and acceleration limits.
    ///
    /// ```math
    /// T = \max\left( \frac{15}{8\,\dot{s}_{\max}},\ \sqrt{\frac{10\sqrt{3}}{3\,\ddot{s}_{\max}}} \right)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `max_rate` - The limit $\dot{s}_{\max} > 0$, in $1/\text{s}$.
    /// * `max_acceleration` - The limit $\ddot{s}_{\max} > 0$, in $1/\text{s}^2$.
    ///
    /// # Returns
    ///
    /// The scaling with the shortest duration that respects both limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if a limit is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$, or is so small or so large
    /// that $T$ is out of range (it overflows, or [`MinimumJerk::new`] rejects it).
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::{MinimumJerk, TimeScaling};
    ///
    /// let scaling = MinimumJerk::with_limits(1.0, 100.0)?;
    /// assert_eq!(scaling.duration(), 1.875);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn with_limits(max_rate: T, max_acceleration: T) -> Result<Self, GuidanceError> {
        let rate_bound = constant::<T>(15.0 / 8.0) / positive(max_rate)?;
        let acceleration_bound =
            (minimum_jerk_peak_acceleration_coefficient::<T>() / positive(max_acceleration)?).sqrt();
        let duration = rate_bound.max(acceleration_bound);
        if !duration.is_finite() {
            return Err(GuidanceError::InvalidParameter);
        }
        Self::new(duration)
    }
}

impl<T: RealField + Copy> TimeScaling for MinimumJerk<T> {
    type Scalar = T;

    fn duration(&self) -> T {
        self.duration
    }

    /// $\dot{s}_{\max} = 15 / (8T)$, at $t = T/2$.
    fn peak_rate(&self) -> T {
        constant::<T>(15.0 / 8.0) / self.duration
    }

    /// $\ddot{s}_{\max} = 10\sqrt{3} / (3T^2)$, at $\tau = 1/2 \mp \sqrt{3}/6$.
    fn peak_acceleration(&self) -> T {
        minimum_jerk_peak_acceleration_coefficient::<T>() / (self.duration * self.duration)
    }

    fn sample(&self, time: T) -> Result<TimeScalingSample<T>, GuidanceError> {
        let time = finite(time)?;
        if time <= T::zero() {
            return Ok(TimeScalingSample::at_rest(T::zero()));
        }
        if time >= self.duration {
            return Ok(TimeScalingSample::at_rest(T::one()));
        }
        let normalized_time = time / self.duration;
        let normalized_time_squared = normalized_time * normalized_time;
        let normalized_time_cubed = normalized_time_squared * normalized_time;
        // The polynomial can round one ULP above its peak, which overflows for a duration that
        // `new` only just accepts.
        let peak_acceleration = self.peak_acceleration();
        Ok(TimeScalingSample {
            value: normalized_time_cubed
                * (constant::<T>(10.0) - constant::<T>(15.0) * normalized_time
                    + constant::<T>(6.0) * normalized_time_squared),
            rate: normalized_time_squared
                * (constant::<T>(30.0) - constant::<T>(60.0) * normalized_time
                    + constant::<T>(30.0) * normalized_time_squared)
                / self.duration,
            acceleration: (normalized_time
                * (constant::<T>(60.0) - constant::<T>(180.0) * normalized_time
                    + constant::<T>(120.0) * normalized_time_squared)
                / (self.duration * self.duration))
                .clamp(-peak_acceleration, peak_acceleration),
        })
    }
}

/// The trapezoidal-velocity time scaling, with a triangle fallback.
///
/// Accelerates at $\ddot{s}_{\max}$ for $t_a$, cruises at $\dot{s}_{\text{peak}}$ for $t_c$,
/// then decelerates for $t_a$. When $\dot{s}_{\max}^2 / \ddot{s}_{\max} > 1$ the cruise
/// phase vanishes and the profile is a triangle that peaks below $\dot{s}_{\max}$:
///
/// ```math
/// \begin{cases}
/// t_a = \dot{s}_{\max} / \ddot{s}_{\max}, \quad
///   t_c = 1/\dot{s}_{\max} - t_a, \quad \dot{s}_{\text{peak}} = \dot{s}_{\max}
///   & \text{if } \dot{s}_{\max}^2 \le \ddot{s}_{\max} \\
/// t_a = 1 / \sqrt{\ddot{s}_{\max}}, \quad t_c = 0, \quad
///   \dot{s}_{\text{peak}} = \sqrt{\ddot{s}_{\max}} & \text{otherwise}
/// \end{cases}
/// ```
///
/// The duration is $T = 2 t_a + t_c$, the shortest possible under both limits. $t_c$ is clamped
/// at zero, because near $\dot{s}_{\max}^2 = \ddot{s}_{\max}$ rounding can make it slightly
/// negative.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::time_scaling::{TimeScaling, Trapezoidal};
///
/// let scaling = Trapezoidal::new(0.5, 1.0)?;
/// assert_eq!(scaling.duration(), 2.5);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trapezoidal<T: RealField + Copy> {
    acceleration: T,
    peak_rate: T,
    acceleration_time: T,
    cruise_time: T,
}

impl<T: RealField + Copy> Trapezoidal<T> {
    /// Creates the fastest trapezoidal scaling within rate and acceleration limits.
    ///
    /// # Arguments
    ///
    /// * `max_rate` - The limit $\dot{s}_{\max} > 0$, in $1/\text{s}$.
    /// * `max_acceleration` - The limit $\ddot{s}_{\max} > 0$, in $1/\text{s}^2$.
    ///
    /// # Returns
    ///
    /// The scaling; a triangle if the cruise rate can't be reached.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if a limit is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$, or is so small that the
    /// duration $T$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::time_scaling::{TimeScaling, Trapezoidal};
    ///
    /// // Too short to reach the rate limit: a triangle with T = 2 / sqrt(4).
    /// assert_eq!(Trapezoidal::new(10.0, 4.0)?.duration(), 1.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(max_rate: T, max_acceleration: T) -> Result<Self, GuidanceError> {
        let max_rate = positive(max_rate)?;
        let acceleration = positive(max_acceleration)?;
        let (peak_rate, cruise_time) = if max_rate * max_rate <= acceleration {
            (max_rate, (T::one() / max_rate - max_rate / acceleration).max(T::zero()))
        } else {
            (acceleration.sqrt(), T::zero())
        };
        let scaling = Self {
            acceleration,
            peak_rate,
            acceleration_time: peak_rate / acceleration,
            cruise_time,
        };
        if !scaling.duration().is_finite() {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(scaling)
    }
}

impl<T: RealField + Copy> TimeScaling for Trapezoidal<T> {
    type Scalar = T;

    fn duration(&self) -> T {
        // Built on the same rounded `cruise_end` that `sample` uses.
        self.acceleration_time + self.cruise_time + self.acceleration_time
    }

    fn peak_rate(&self) -> T {
        self.peak_rate
    }

    fn peak_acceleration(&self) -> T {
        self.acceleration
    }

    fn sample(&self, time: T) -> Result<TimeScalingSample<T>, GuidanceError> {
        let time = finite(time)?;
        let half = constant::<T>(0.5);
        let cruise_end = self.acceleration_time + self.cruise_time;
        let duration = self.duration();
        Ok(if time <= T::zero() {
            TimeScalingSample::at_rest(T::zero())
        } else if time < self.acceleration_time {
            TimeScalingSample {
                value: half * self.acceleration * time * time,
                rate: self.acceleration * time,
                acceleration: self.acceleration,
            }
        } else if time < cruise_end {
            // The value deceleration starts from, which a rounded `cruise_end` must not pass.
            let cruise_limit = T::one() - half * self.acceleration * self.acceleration_time * self.acceleration_time;
            TimeScalingSample {
                value: (half * self.peak_rate * self.acceleration_time
                    + self.peak_rate * (time - self.acceleration_time))
                    .min(cruise_limit),
                rate: self.peak_rate,
                acceleration: T::zero(),
            }
        } else if time < duration {
            // When the cruise is far longer than the ramps, `duration - time` can round up to
            // several times the ramp.
            let time_to_go = (duration - time).min(self.acceleration_time);
            TimeScalingSample {
                value: T::one() - half * self.acceleration * time_to_go * time_to_go,
                rate: (self.acceleration * time_to_go).min(self.peak_rate),
                acceleration: -self.acceleration,
            }
        } else {
            TimeScalingSample::at_rest(T::one())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{MinimumJerk, TimeScaling, TimeScalingSample, Trapezoidal};
    use crate::GuidanceError;

    const TOLERANCE: f64 = 1e-12;

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < TOLERANCE, "{actual} != {expected}");
    }

    /// Central differences of `value` and `rate` match `rate` and `acceleration`.
    fn assert_derivatives_consistent(scaling: &impl TimeScaling<Scalar = f64>) {
        let step = 1e-6;
        let duration = scaling.duration();
        for index in 1..100_u32 {
            let time = duration * f64::from(index) / 100.0;
            let before = scaling.sample(time - step).unwrap();
            let after = scaling.sample(time + step).unwrap();
            let now = scaling.sample(time).unwrap();
            assert!(((after.value - before.value) / (2.0 * step) - now.rate).abs() < 1e-5);
            let acceleration = (after.rate - before.rate) / (2.0 * step);
            // Trapezoidal acceleration jumps at phase boundaries; skip samples straddling one.
            if (before.acceleration - after.acceleration).abs() < TOLERANCE {
                assert!((acceleration - now.acceleration).abs() < 1e-5);
            }
        }
    }

    fn assert_boundaries(scaling: &impl TimeScaling<Scalar = f64>) {
        let duration = scaling.duration();
        let rest_start = TimeScalingSample {
            value: 0.0,
            rate: 0.0,
            acceleration: 0.0,
        };
        let rest_end = TimeScalingSample {
            value: 1.0,
            rate: 0.0,
            acceleration: 0.0,
        };
        assert_eq!(scaling.sample(0.0).unwrap(), rest_start);
        assert_eq!(scaling.sample(-5.0).unwrap(), rest_start);
        assert_eq!(scaling.sample(duration).unwrap(), rest_end);
        assert_eq!(scaling.sample(duration + 5.0).unwrap(), rest_end);
        assert_eq!(scaling.sample(f64::INFINITY), Err(GuidanceError::NonFinite));
    }

    #[test]
    fn minimum_jerk_boundaries_and_derivatives() {
        let scaling = MinimumJerk::new(2.0).unwrap();
        assert_boundaries(&scaling);
        assert_derivatives_consistent(&scaling);
        let middle = scaling.sample(1.0).unwrap();
        assert_close(middle.value, 0.5);
        assert_close(middle.rate, 15.0 / 8.0 / 2.0);
        assert_close(middle.acceleration, 0.0);
    }

    #[test]
    fn minimum_jerk_limits_are_met_and_tight() {
        for (max_rate, max_acceleration) in [(1.0, 100.0), (100.0, 1.0), (0.3, 0.2)] {
            let scaling = MinimumJerk::with_limits(max_rate, max_acceleration).unwrap();
            let (mut peak_rate, mut peak_acceleration) = (0.0_f64, 0.0_f64);
            for index in 0..=10_000_u32 {
                let time = scaling.duration() * f64::from(index) / 10_000.0;
                let sample = scaling.sample(time).unwrap();
                peak_rate = peak_rate.max(sample.rate);
                peak_acceleration = peak_acceleration.max(sample.acceleration.abs());
            }
            assert!(peak_rate <= max_rate + 1e-9 && peak_acceleration <= max_acceleration + 1e-9);
            assert!((peak_rate - scaling.peak_rate()).abs() < 1e-6);
            assert!((peak_acceleration - scaling.peak_acceleration()).abs() < 1e-6);
            let rate_tight = (peak_rate - max_rate).abs() < 1e-6;
            let acceleration_tight = (peak_acceleration - max_acceleration).abs() < 1e-6;
            assert!(rate_tight || acceleration_tight);
        }
    }

    #[test]
    fn trapezoid_and_triangle() {
        let trapezoid = Trapezoidal::new(0.5, 1.0).unwrap();
        assert_close(trapezoid.duration(), 2.5);
        assert_boundaries(&trapezoid);
        assert_derivatives_consistent(&trapezoid);
        assert_close(trapezoid.sample(1.25).unwrap().value, 0.5);
        assert_close(trapezoid.sample(1.25).unwrap().rate, 0.5);

        assert_close(trapezoid.peak_rate(), 0.5);
        assert_close(trapezoid.peak_acceleration(), 1.0);

        let triangle = Trapezoidal::new(10.0, 4.0).unwrap();
        assert_close(triangle.duration(), 1.0);
        assert_close(triangle.peak_rate(), 2.0);
        assert_close(triangle.peak_acceleration(), 4.0);
        assert_boundaries(&triangle);
        assert_derivatives_consistent(&triangle);
        assert_close(triangle.sample(0.5).unwrap().rate, 2.0);
    }

    #[test]
    fn rejects_bad_parameters() {
        assert_eq!(MinimumJerk::new(f64::NAN), Err(GuidanceError::NonFinite));
        assert_eq!(MinimumJerk::new(-1.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(MinimumJerk::with_limits(0.0, 1.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(MinimumJerk::with_limits(1.0, f64::NAN), Err(GuidanceError::NonFinite));
        assert_eq!(Trapezoidal::new(1.0, 0.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(Trapezoidal::new(f64::INFINITY, 1.0), Err(GuidanceError::NonFinite));
    }

    #[test]
    fn rejects_durations_whose_derivatives_overflow() {
        // T^2 underflows to zero, so the acceleration would be 0/0 or infinite.
        assert_eq!(MinimumJerk::new(1e-30_f32), Err(GuidanceError::InvalidParameter));
        assert_eq!(MinimumJerk::new(1e-310), Err(GuidanceError::InvalidParameter));
        // A rate limit so small that T = 15 / (8 max_rate) overflows.
        assert_eq!(
            MinimumJerk::with_limits(1e-310, 1.0),
            Err(GuidanceError::InvalidParameter)
        );
        // A rate limit so small that the cruise time 1 / max_rate overflows.
        assert_eq!(Trapezoidal::new(1e-39_f32, 1.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(Trapezoidal::new(1e-310, 1.0), Err(GuidanceError::InvalidParameter));
        // Short but representable durations still sample finite values.
        let short = MinimumJerk::new(1e-6_f32).unwrap();
        let sample = short.sample(0.2e-6).unwrap();
        assert!(sample.rate.is_finite() && sample.acceleration.is_finite());
    }

    #[test]
    fn cruise_time_is_never_negative() {
        // Here max_rate^2 <= max_acceleration, yet 1/max_rate - max_rate/max_acceleration rounds
        // to -2.2e-16.
        let scaling = Trapezoidal::new(0.792_431_127_318_358_2, 0.627_947_091_543_044).unwrap();
        assert!(scaling.cruise_time >= 0.0);
        assert!(scaling.duration() >= 2.0 * scaling.acceleration_time);
        assert_boundaries(&scaling);
        assert_derivatives_consistent(&scaling);
    }

    #[test]
    fn works_in_f32() {
        let scaling = Trapezoidal::new(1.0_f32, 1.0).unwrap();
        assert!((scaling.sample(1.0).unwrap().value - 0.5).abs() < 1e-6);
        let scaling = MinimumJerk::new(1.0_f32).unwrap();
        assert!((scaling.sample(0.5).unwrap().value - 0.5).abs() < 1e-6);
    }
}
