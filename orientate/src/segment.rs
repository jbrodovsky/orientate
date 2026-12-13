//! Rest-to-rest segments: a path from a start to a goal, moved along by a time scaling.
//!
//! A segment pairs a path $q(s)$, $s \in [0, 1]$, with a [`TimeScaling`] $s(t)$. Because $s$ is
//! one scalar, every axis starts and finishes at the same time. A [`LinearSegment`] moves along
//! the straight line from $q_0$ to $q_f$ in an $N$-dimensional configuration space:
//!
//! ```math
//! q(t) = q_0 + \left( q_f - q_0 \right) s(t), \qquad
//! \dot{q}(t) = \left( q_f - q_0 \right) \dot{s}(t), \qquad
//! \ddot{q}(t) = \left( q_f - q_0 \right) \ddot{s}(t)
//! ```
//!
//! # Per-axis limits
//!
//! With a velocity limit $v_{\max,j}$ and an acceleration limit $a_{\max,j}$ on each axis $j$,
//! the axis that needs longest sets the limits on the path parameter, and every other axis moves
//! proportionally slower:
//!
//! ```math
//! \dot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{v_{\max,j}}{|\Delta q_j|}, \qquad
//! \ddot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{a_{\max,j}}{|\Delta q_j|}, \qquad
//! \Delta q = q_f - q_0
//! ```
//!
//! The fastest scaling within $\dot{s}_{\max}$ and $\ddot{s}_{\max}$ then gives the shortest
//! duration in which no axis exceeds its limits. The axes stay in phase, so the path stays a
//! straight line.
//!
//! # Examples
//!
//! A 6-axis arm moves between two joint configurations as fast as its joint limits allow:
//!
//! ```
//! use nalgebra::Vector6;
//! use orientate::{GuidanceError, LinearSegment, Reference};
//!
//! let home = Vector6::<f64>::zeros();
//! let target = Vector6::new(0.0, -0.5, 1.2, 0.0, 0.8, 0.0);
//! let max_velocity = Vector6::repeat(1.0); // rad/s
//! let max_acceleration = Vector6::repeat(2.0); // rad/s^2
//! let segment = LinearSegment::trapezoidal(home, target, max_velocity, max_acceleration)?;
//!
//! // Joint 3 moves furthest, so it alone reaches 1 rad/s; the others are slower.
//! let cruise = segment.sample(segment.duration() / 2.0)?;
//! assert_eq!(cruise.velocity[2], 1.0);
//! assert_eq!(cruise.velocity.amax(), 1.0);
//! assert_eq!(segment.sample(segment.duration())?.position, target);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{RealField, SVector};

use crate::reference::Reference;
use crate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal};
use crate::validate::{finite, finite_vector, positive};
use crate::{GuidanceError, Setpoint};

/// A straight-line, rest-to-rest move from $q_0$ to $q_f$ along a time scaling.
///
/// Build one with a duration ([`LinearSegment::minimum_jerk`]), with per-axis limits
/// ([`LinearSegment::trapezoidal`], [`LinearSegment::minimum_jerk_with_limits`]), or from any
/// [`TimeScaling`] ([`LinearSegment::new`]). Sample it through [`Reference`], or play it back
/// with a [`Sampler`](crate::Sampler).
///
/// # Invariant
///
/// $q_0$, $q_f$ and $\Delta q = q_f - q_0$ are finite, and so are
/// $\lVert \Delta q \rVert_\infty \dot{s}_{\text{peak}}$ and
/// $\lVert \Delta q \rVert_\infty \ddot{s}_{\text{peak}}$, so every sample is finite.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::{GuidanceError, LinearSegment, Reference, Setpoint};
///
/// let segment = LinearSegment::minimum_jerk(Vector2::new(1.0, 1.0), Vector2::new(3.0, 5.0), 2.0)?;
/// assert_eq!(segment.sample(0.0)?, Setpoint::hold(Vector2::new(1.0, 1.0)));
/// assert_eq!(segment.sample(1.0)?.position, Vector2::new(2.0, 3.0));
/// assert_eq!(segment.sample(2.0)?, Setpoint::hold(Vector2::new(3.0, 5.0)));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearSegment<T: RealField + Copy, const N: usize, S> {
    start: SVector<T, N>,
    goal: SVector<T, N>,
    displacement: SVector<T, N>,
    scaling: S,
}

impl<T: RealField + Copy, const N: usize, S: TimeScaling<Scalar = T>> LinearSegment<T, N, S> {
    /// Creates a segment that moves along any time scaling.
    ///
    /// # Arguments
    ///
    /// * `start` - The start configuration $q_0$.
    /// * `goal` - The goal configuration $q_f$.
    /// * `scaling` - The time scaling $s(t)$; its duration is the segment's.
    ///
    /// # Returns
    ///
    /// The checked segment.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `start` or `goal` contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if the scaling's duration is not finite and $> 0$, or
    /// if $\Delta q$, the peak velocity $\lVert \Delta q \rVert_\infty \dot{s}_{\text{peak}}$ or
    /// the peak acceleration $\lVert \Delta q \rVert_\infty \ddot{s}_{\text{peak}}$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::time_scaling::Trapezoidal;
    /// use orientate::{GuidanceError, LinearSegment, Reference};
    ///
    /// // A trapezoid on the path parameter: s cruises at 0.5 / s, so q at 2 m/s over 4 m.
    /// let scaling = Trapezoidal::new(0.5, 1.0)?;
    /// let segment = LinearSegment::new(Vector1::new(0.0), Vector1::new(4.0), scaling)?;
    /// assert_eq!(segment.sample(1.25)?.velocity.x, 2.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(start: SVector<T, N>, goal: SVector<T, N>, scaling: S) -> Result<Self, GuidanceError> {
        let displacement = displacement(&start, &goal)?;
        let longest_axis = displacement.amax();
        let duration_valid = positive(scaling.duration()).is_ok();
        let peaks_finite = finite(longest_axis * scaling.peak_rate()).is_ok()
            && finite(longest_axis * scaling.peak_acceleration()).is_ok();
        if !(duration_valid && peaks_finite) {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            start,
            goal,
            displacement,
            scaling,
        })
    }

    /// The start configuration.
    ///
    /// # Returns
    ///
    /// $q_0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, LinearSegment};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector2::new(1.0, 2.0), Vector2::zeros(), 1.0)?;
    /// assert_eq!(segment.start(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn start(&self) -> &SVector<T, N> {
        &self.start
    }

    /// The goal configuration.
    ///
    /// # Returns
    ///
    /// $q_f$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, LinearSegment};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector2::zeros(), Vector2::new(1.0, 2.0), 1.0)?;
    /// assert_eq!(segment.goal(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn goal(&self) -> &SVector<T, N> {
        &self.goal
    }

    /// The time scaling the segment moves along.
    ///
    /// # Returns
    ///
    /// The scaling $s(t)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::time_scaling::TimeScaling;
    /// use orientate::{GuidanceError, LinearSegment};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(1.0), 2.0)?;
    /// assert_eq!(segment.scaling().peak_rate(), 15.0 / 16.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn scaling(&self) -> &S {
        &self.scaling
    }
}

impl<T: RealField + Copy, const N: usize> LinearSegment<T, N, MinimumJerk<T>> {
    /// Creates a minimum-jerk segment with a given duration.
    ///
    /// # Arguments
    ///
    /// * `start` - The start configuration $q_0$.
    /// * `goal` - The goal configuration $q_f$.
    /// * `duration` - The duration $T > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// The segment along [`MinimumJerk`].
    ///
    /// # Errors
    ///
    /// As [`MinimumJerk::new`] for the duration, and as [`LinearSegment::new`] for the
    /// configurations.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use orientate::{GuidanceError, LinearSegment, Reference};
    ///
    /// let goal = Vector3::new(1.0, 2.0, 3.0);
    /// let segment = LinearSegment::minimum_jerk(Vector3::zeros(), goal, 2.0)?;
    /// let middle = segment.sample(1.0)?;
    /// assert_eq!(middle.position, goal / 2.0);
    /// assert_eq!(middle.acceleration, Vector3::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn minimum_jerk(start: SVector<T, N>, goal: SVector<T, N>, duration: T) -> Result<Self, GuidanceError> {
        Self::new(start, goal, MinimumJerk::new(duration)?)
    }

    /// Creates the fastest minimum-jerk segment within per-axis limits.
    ///
    /// The limits on the path parameter come from the axis that needs longest (see the
    /// [module docs](self)), then [`MinimumJerk::with_limits`] gives the duration.
    ///
    /// # Arguments
    ///
    /// * `start` - The start configuration $q_0$.
    /// * `goal` - The goal configuration $q_f$.
    /// * `max_velocity` - The limit $v_{\max,j} > 0$ on each $|\dot{q}_j|$.
    /// * `max_acceleration` - The limit $a_{\max,j} > 0$ on each $|\ddot{q}_j|$.
    ///
    /// # Returns
    ///
    /// The segment with the shortest duration in which no axis exceeds its limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$, if $q_0 = q_f$ (no axis
    /// moves, so there is no fastest duration), or if the duration is out of range (see
    /// [`MinimumJerk::with_limits`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, LinearSegment, Reference};
    ///
    /// // Axis 0 moves 4 m at up to 2 m/s, so its velocity sets T = 15 * 4 / (8 * 2).
    /// let segment = LinearSegment::minimum_jerk_with_limits(
    ///     Vector2::zeros(),
    ///     Vector2::new(4.0, 1.0),
    ///     Vector2::new(2.0, 2.0),
    ///     Vector2::new(100.0, 100.0),
    /// )?;
    /// assert_eq!(segment.duration(), 3.75);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn minimum_jerk_with_limits(
        start: SVector<T, N>,
        goal: SVector<T, N>,
        max_velocity: SVector<T, N>,
        max_acceleration: SVector<T, N>,
    ) -> Result<Self, GuidanceError> {
        let (max_path_rate, max_path_acceleration) =
            path_parameter_limits(&start, &goal, &max_velocity, &max_acceleration)?;
        Self::new(
            start,
            goal,
            MinimumJerk::with_limits(max_path_rate, max_path_acceleration)?,
        )
    }
}

impl<T: RealField + Copy, const N: usize> LinearSegment<T, N, Trapezoidal<T>> {
    /// Creates the fastest trapezoidal-velocity segment within per-axis limits.
    ///
    /// The limits on the path parameter come from the axis that needs longest (see the
    /// [module docs](self)), then [`Trapezoidal::new`] gives the profile: that axis reaches its
    /// velocity limit, or its acceleration limit if the move is too short to cruise.
    ///
    /// # Arguments
    ///
    /// * `start` - The start configuration $q_0$.
    /// * `goal` - The goal configuration $q_f$.
    /// * `max_velocity` - The limit $v_{\max,j} > 0$ on each $|\dot{q}_j|$.
    /// * `max_acceleration` - The limit $a_{\max,j} > 0$ on each $|\ddot{q}_j|$.
    ///
    /// # Returns
    ///
    /// The segment with the shortest duration in which no axis exceeds its limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$, if $q_0 = q_f$ (no axis
    /// moves, so there is no fastest duration), or if the duration is out of range (see
    /// [`Trapezoidal::new`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, LinearSegment, Reference};
    ///
    /// // 2 m at up to 1 m/s and 1 m/s^2: 1 s to accelerate, 1 s cruising, 1 s to stop.
    /// let segment = LinearSegment::trapezoidal(
    ///     Vector2::zeros(),
    ///     Vector2::new(2.0, 0.0),
    ///     Vector2::new(1.0, 1.0),
    ///     Vector2::new(1.0, 1.0),
    /// )?;
    /// assert_eq!(segment.duration(), 3.0);
    /// assert_eq!(segment.sample(1.5)?.velocity, Vector2::new(1.0, 0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn trapezoidal(
        start: SVector<T, N>,
        goal: SVector<T, N>,
        max_velocity: SVector<T, N>,
        max_acceleration: SVector<T, N>,
    ) -> Result<Self, GuidanceError> {
        let (max_path_rate, max_path_acceleration) =
            path_parameter_limits(&start, &goal, &max_velocity, &max_acceleration)?;
        Self::new(start, goal, Trapezoidal::new(max_path_rate, max_path_acceleration)?)
    }
}

impl<T: RealField + Copy, const N: usize, S: TimeScaling<Scalar = T>> Reference for LinearSegment<T, N, S> {
    type Scalar = T;
    type Setpoint = Setpoint<T, N>;

    fn duration(&self) -> T {
        self.scaling.duration()
    }

    /// Evaluates $q$, $\dot{q}$ and $\ddot{q}$ at $t$. The position is computed as
    /// $q_0 (1 - s) + q_f s$, so it is exactly $q_0$ at the start and exactly $q_f$ at the end.
    fn sample(&self, time: T) -> Result<Setpoint<T, N>, GuidanceError> {
        let path_parameter = self.scaling.sample(time)?;
        let setpoint = Setpoint::new(
            self.start * (T::one() - path_parameter.value) + self.goal * path_parameter.value,
            self.displacement * path_parameter.rate,
            self.displacement * path_parameter.acceleration,
        );
        if setpoint.is_finite() {
            Ok(setpoint)
        } else {
            Err(GuidanceError::NonFinite)
        }
    }
}

/// Checks both ends and returns $\Delta q = q_f - q_0$.
fn displacement<T: RealField + Copy, const N: usize>(
    start: &SVector<T, N>,
    goal: &SVector<T, N>,
) -> Result<SVector<T, N>, GuidanceError> {
    finite_vector(start)?;
    finite_vector(goal)?;
    let displacement = goal - start;
    finite_vector(&displacement).map_err(|_| GuidanceError::InvalidParameter)?;
    Ok(displacement)
}

/// Converts per-axis limits to limits on the path parameter, from the axis that needs longest.
///
/// ```math
/// \dot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{v_{\max,j}}{|\Delta q_j|}, \qquad
/// \ddot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{a_{\max,j}}{|\Delta q_j|}
/// ```
fn path_parameter_limits<T: RealField + Copy, const N: usize>(
    start: &SVector<T, N>,
    goal: &SVector<T, N>,
    max_velocity: &SVector<T, N>,
    max_acceleration: &SVector<T, N>,
) -> Result<(T, T), GuidanceError> {
    let displacement = displacement(start, goal)?;
    let mut limits: Option<(T, T)> = None;
    for ((axis_displacement, axis_max_velocity), axis_max_acceleration) in displacement
        .iter()
        .zip(max_velocity.iter())
        .zip(max_acceleration.iter())
    {
        let axis_max_velocity = positive(*axis_max_velocity)?;
        let axis_max_acceleration = positive(*axis_max_acceleration)?;
        let distance = axis_displacement.abs();
        if distance > T::zero() {
            let axis_limits = (axis_max_velocity / distance, axis_max_acceleration / distance);
            limits = Some(limits.map_or(axis_limits, |(max_path_rate, max_path_acceleration)| {
                (
                    max_path_rate.min(axis_limits.0),
                    max_path_acceleration.min(axis_limits.1),
                )
            }));
        }
    }
    let (max_path_rate, max_path_acceleration) = limits.ok_or(GuidanceError::InvalidParameter)?;
    if !(max_path_rate.is_finite() && max_path_acceleration.is_finite()) {
        return Err(GuidanceError::InvalidParameter);
    }
    Ok((max_path_rate, max_path_acceleration))
}

#[cfg(test)]
mod tests {
    use super::LinearSegment;
    use crate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal};
    use crate::{GuidanceError, Reference, Setpoint};
    use nalgebra::{SVector, Vector1, Vector2, Vector3};

    /// Samples `segment` densely and returns the largest $|\dot{q}_j|$ and $|\ddot{q}_j|$ per axis.
    fn peaks<const N: usize, S: TimeScaling<Scalar = f64>>(
        segment: &LinearSegment<f64, N, S>,
    ) -> (SVector<f64, N>, SVector<f64, N>) {
        let (mut velocity, mut acceleration) = (SVector::<f64, N>::zeros(), SVector::<f64, N>::zeros());
        for index in 0..=10_000_u32 {
            let time = segment.duration() * f64::from(index) / 10_000.0;
            let sample = segment.sample(time).unwrap();
            velocity = velocity.sup(&sample.velocity.abs());
            acceleration = acceleration.sup(&sample.acceleration.abs());
        }
        (velocity, acceleration)
    }

    /// Central differences of position and velocity match velocity and acceleration.
    fn assert_derivatives_consistent<const N: usize, S: TimeScaling<Scalar = f64>>(segment: &LinearSegment<f64, N, S>) {
        let step = 1e-6;
        for index in 1..100_u32 {
            let time = segment.duration() * f64::from(index) / 100.0;
            let (before, now, after) = (
                segment.sample(time - step).unwrap(),
                segment.sample(time).unwrap(),
                segment.sample(time + step).unwrap(),
            );
            assert!(((after.position - before.position) / (2.0 * step) - now.velocity).amax() < 1e-5);
            let acceleration = (after.velocity - before.velocity) / (2.0 * step);
            if (after.acceleration - before.acceleration).amax() < 1e-9 {
                assert!((acceleration - now.acceleration).amax() < 1e-5);
            }
        }
    }

    fn assert_boundaries_exact<const N: usize, S: TimeScaling<Scalar = f64>>(segment: &LinearSegment<f64, N, S>) {
        let duration = segment.duration();
        let at_start = Setpoint::hold(*segment.start());
        let at_goal = Setpoint::hold(*segment.goal());
        assert_eq!(segment.sample(-1.0).unwrap(), at_start);
        assert_eq!(segment.sample(0.0).unwrap(), at_start);
        assert_eq!(segment.sample(duration).unwrap(), at_goal);
        assert_eq!(segment.sample(duration + 1.0).unwrap(), at_goal);
        assert_eq!(segment.sample(f64::NAN), Err(GuidanceError::NonFinite));
    }

    #[test]
    fn minimum_jerk_meets_boundaries_exactly_and_stays_on_the_line() {
        let start = Vector3::new(0.1, -0.7, 2.3);
        let goal = Vector3::new(-1.9, 0.3, 0.7);
        let segment = LinearSegment::minimum_jerk(start, goal, 1.7).unwrap();
        assert_boundaries_exact(&segment);
        assert_derivatives_consistent(&segment);
        let direction = (goal - start).normalize();
        for index in 0..=20_u32 {
            let sample = segment.sample(1.7 * f64::from(index) / 20.0).unwrap();
            let offset = sample.position - start;
            assert!((offset - direction * offset.dot(&direction)).amax() < 1e-12);
            assert!(sample.velocity.cross(&direction).amax() < 1e-12);
        }
    }

    #[test]
    fn trapezoidal_limits_are_met_and_tight_on_the_slowest_axis() {
        let start = Vector3::new(0.0, 0.0, 0.0);
        let goal = Vector3::new(3.0, -1.0, 0.5);
        let max_velocity = Vector3::new(1.0, 2.0, 0.1);
        let max_acceleration = Vector3::new(2.0, 2.0, 2.0);
        let segment = LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration).unwrap();
        assert_boundaries_exact(&segment);
        assert_derivatives_consistent(&segment);
        let (velocity, acceleration) = peaks(&segment);
        for axis in 0..3 {
            assert!(velocity[axis] <= max_velocity[axis] * (1.0 + 1e-12), "axis {axis}");
            assert!(
                acceleration[axis] <= max_acceleration[axis] * (1.0 + 1e-12),
                "axis {axis}"
            );
        }
        // Axis 2 needs 0.5 / 0.1 = 5 s at full speed, the longest; it alone reaches its limit.
        assert!((velocity[2] - 0.1).abs() < 1e-12);
        assert!(velocity[0] < max_velocity[0] && velocity[1] < max_velocity[1]);
    }

    #[test]
    fn short_moves_are_limited_by_acceleration() {
        let segment = LinearSegment::trapezoidal(
            Vector2::zeros(),
            Vector2::new(0.01, 0.02),
            Vector2::repeat(1.0),
            Vector2::new(1.0, 1.0),
        )
        .unwrap();
        let (velocity, acceleration) = peaks(&segment);
        assert!((acceleration[1] - 1.0).abs() < 1e-12);
        assert!(velocity[1] < 1.0);
        let minimum_jerk = LinearSegment::minimum_jerk_with_limits(
            Vector2::zeros(),
            Vector2::new(0.01, 0.02),
            Vector2::repeat(1.0),
            Vector2::new(1.0, 1.0),
        )
        .unwrap();
        assert_boundaries_exact(&minimum_jerk);
        let (velocity, acceleration) = peaks(&minimum_jerk);
        assert!((acceleration[1] - 1.0).abs() < 1e-6 && acceleration[1] <= 1.0 + 1e-12);
        assert!(velocity.amax() < 1.0);
    }

    #[test]
    fn minimum_jerk_with_limits_matches_its_scaling() {
        let segment = LinearSegment::minimum_jerk_with_limits(
            Vector2::new(1.0, 1.0),
            Vector2::new(5.0, 2.0),
            Vector2::new(2.0, 2.0),
            Vector2::new(100.0, 100.0),
        )
        .unwrap();
        assert_eq!(segment.duration(), 3.75);
        assert_eq!(segment.scaling(), &MinimumJerk::with_limits(0.5, 25.0).unwrap());
        let (velocity, _) = peaks(&segment);
        assert!((velocity[0] - 2.0).abs() < 1e-6 && velocity[0] <= 2.0 + 1e-12);
    }

    #[test]
    fn any_scaling_with_equal_ends_holds() {
        let point = Vector2::new(1.0, -1.0);
        let segment = LinearSegment::new(point, point, Trapezoidal::new(1.0, 1.0).unwrap()).unwrap();
        for time in [0.0, 0.7, 1.3, 5.0] {
            assert_eq!(segment.sample(time).unwrap(), Setpoint::hold(point));
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let origin = Vector2::new(0.0, 0.0);
        let goal = Vector2::new(1.0, 1.0);
        let limits = Vector2::repeat(1.0);
        let cases = [
            (
                LinearSegment::minimum_jerk(Vector2::new(f64::NAN, 0.0), goal, 1.0).map(|_| ()),
                GuidanceError::NonFinite,
            ),
            (
                LinearSegment::minimum_jerk(origin, goal, 0.0).map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
            (
                LinearSegment::minimum_jerk(Vector2::repeat(-1e308), Vector2::repeat(1e308), 1.0).map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
            (
                LinearSegment::trapezoidal(origin, goal, Vector2::new(1.0, 0.0), limits).map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
            (
                LinearSegment::trapezoidal(origin, goal, limits, Vector2::new(f64::INFINITY, 1.0)).map(|_| ()),
                GuidanceError::NonFinite,
            ),
            (
                LinearSegment::trapezoidal(goal, goal, limits, limits).map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
            (
                LinearSegment::minimum_jerk_with_limits(origin, goal, Vector2::new(1.0, -1.0), limits).map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
            // A limit of 1e308 over a 1e-308 move overflows the path-parameter rate.
            (
                LinearSegment::trapezoidal(origin, Vector2::new(1e-308, 0.0), Vector2::repeat(1e308), limits)
                    .map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
            // A 1 s minimum-jerk move of 1e308 peaks at 1.875e308 m/s.
            (
                LinearSegment::minimum_jerk(origin, Vector2::new(1e308, 0.0), 1.0).map(|_| ()),
                GuidanceError::InvalidParameter,
            ),
        ];
        for (result, expected) in cases {
            assert_eq!(result, Err(expected));
        }
    }

    #[test]
    fn works_in_f32() {
        let segment = LinearSegment::trapezoidal(
            Vector1::new(0.0_f32),
            Vector1::new(2.0),
            Vector1::new(1.0),
            Vector1::new(1.0),
        )
        .unwrap();
        assert!((segment.duration() - 3.0).abs() < 1e-6);
        assert_eq!(segment.sample(3.0).unwrap().position, Vector1::new(2.0));
        assert!((segment.sample(1.5).unwrap().velocity.x - 1.0).abs() < 1e-6);
    }
}
