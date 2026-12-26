//! Rest-to-rest segments: a path from a start to a goal, moved along by a time scaling.
//!
//! A segment pairs a path $q(s)$, $s \in [0, 1]$, with a [`TimeScaling`] $s(t)$. Because $s$ is
//! one scalar, every axis starts and finishes at the same time. A [`LinearSegment`] moves along
//! the straight line, the geodesic, from $q_0$ to $q_f$ in any [`Configuration`] space:
//!
//! ```math
//! q(t) = q_0 \boxplus \Delta q \, s(t), \qquad
//! \dot{q}(t) = \Delta q \, \dot{s}(t), \qquad
//! \ddot{q}(t) = \Delta q \, \ddot{s}(t), \qquad
//! \Delta q = q_f \boxminus q_0
//! ```
//!
//! For a vector that is $q_0 + (q_f - q_0) s(t)$. For an orientation
//! ([`So3`](crate::configuration::So3)) it is slerp: the body turns about the fixed axis of the
//! shortest rotation, $\Delta q = \phi = q_f \boxminus q_0$ with $\lVert \phi \rVert \le \pi$,
//! and the velocity and acceleration are the angular velocity and acceleration in the body frame
//! (for [`Right`](crate::configuration::Right)) or world frame (for
//! [`Left`](crate::configuration::Left); see [`Setpoint`]). Since the body turns about $\phi$
//! itself, $\phi$ is the same vector in the body frame and the fixed frame throughout. If $q_f$
//! is on the far hemisphere from $q_0$ the segment ends at $-q_f$, the same rotation, so the
//! quaternion stays continuous.
//!
//! # Per-axis limits
//!
//! With a velocity limit $v_{\max,j}$ and an acceleration limit $a_{\max,j}$ on each axis $j$
//! of the tangent space (each joint, or each body axis for a rotation), the axis that needs
//! longest sets the limits on the path parameter, and every other axis moves proportionally
//! slower:
//!
//! ```math
//! \dot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{v_{\max,j}}{|\Delta q_j|}, \qquad
//! \ddot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{a_{\max,j}}{|\Delta q_j|}
//! ```
//!
//! The fastest scaling within $\dot{s}_{\max}$ and $\ddot{s}_{\max}$ then gives the shortest
//! duration in which no axis exceeds its limits. The axes stay in phase, so the path stays a
//! straight line. A limit on $\lVert \omega \rVert$ instead is a scaling built with the limits
//! divided by the angle, passed to [`LinearSegment::new`].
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

use nalgebra::allocator::Allocator;
use nalgebra::{ComplexField, DefaultAllocator, DimName, OVector, Owned, RealField};

use crate::configuration::{Configuration, Tangent};
use crate::reference::Reference;
use crate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal};
use crate::validate::{finite, positive, valid_configuration};
use crate::{GuidanceError, Setpoint};

/// A straight-line (geodesic), rest-to-rest move from $q_0$ to $q_f$ along a time scaling.
///
/// Build one with a duration ([`LinearSegment::minimum_jerk`]), with per-axis limits
/// ([`LinearSegment::trapezoidal`], [`LinearSegment::minimum_jerk_with_limits`]), or from any
/// [`TimeScaling`] ([`LinearSegment::new`]). Sample it through [`Reference`], or play it back
/// with a [`Sampler`](crate::Sampler).
///
/// # Invariant
///
/// $q_0$ and $q_f$ are finite and valid, $\Delta q = q_f \boxminus q_0$ is finite, and so are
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
///
/// A quarter turn in yaw, then a check that the body ends up where it should:
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::Vector3;
/// use orientate::{GuidanceError, LinearSegment, Reference, Setpoint};
///
/// let level: So3<f64, Right> = So3::identity();
/// let yawed: So3<f64, Right> = So3::from_axis_radians(&Vector3::z_axis(), FRAC_PI_2);
/// let segment = LinearSegment::minimum_jerk(level, yawed, 2.0)?;
///
/// let middle = segment.sample(1.0)?;
/// assert!((middle.position.unit_quaternion().euler_angles().2 - FRAC_PI_2 / 2.0).abs() < 1e-15);
/// // Turning about z at the minimum-jerk peak rate, 15 / 8 of the average.
/// assert!((middle.velocity - Vector3::z() * (FRAC_PI_2 / 2.0 * 15.0 / 8.0)).norm() < 1e-15);
/// assert_eq!(segment.sample(2.0)?, Setpoint::hold(yawed));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSegment<C: Configuration, S>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    start: C,
    goal: C,
    displacement: Tangent<C>,
    scaling: S,
}

impl<C: Configuration, S: Copy> Copy for LinearSegment<C, S>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Owned<C::Scalar, C::Dim>: Copy,
{
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, S: TimeScaling<Scalar = T>> LinearSegment<C, S>
where
    DefaultAllocator: Allocator<C::Dim>,
{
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
    /// [`GuidanceError::InvalidParameter`] if either fails [`Configuration::is_valid`] (a
    /// quaternion that is not unit length), if the scaling's duration is not finite and $> 0$,
    /// or if $\Delta q$, the peak velocity $\lVert \Delta q \rVert_\infty \dot{s}_{\text{peak}}$ or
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
    pub fn new(start: C, goal: C, scaling: S) -> Result<Self, GuidanceError> {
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
    pub const fn start(&self) -> &C {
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
    pub const fn goal(&self) -> &C {
        &self.goal
    }

    /// The change along the whole segment.
    ///
    /// # Returns
    ///
    /// $\Delta q = q_f \boxminus q_0$: $q_f - q_0$ for a vector, the rotation vector
    /// $\phi = \operatorname{Log}(q_0^{-1} \otimes q_f)$ in the body frame for an orientation.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::Vector3;
    /// use orientate::{GuidanceError, LinearSegment};
    ///
    /// let goal: So3<f64, Right> = So3::from_axis_radians(&Vector3::y_axis(), 0.5);
    /// let segment = LinearSegment::minimum_jerk(So3::identity(), goal, 1.0)?;
    /// assert!((segment.displacement() - Vector3::new(0.0, 0.5, 0.0)).norm() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn displacement(&self) -> &Tangent<C> {
        &self.displacement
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

impl<C: Configuration<Scalar = T>, T: RealField + Copy> LinearSegment<C, MinimumJerk<T>>
where
    DefaultAllocator: Allocator<C::Dim>,
    Owned<T, C::Dim>: Copy,
{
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
    pub fn minimum_jerk(start: C, goal: C, duration: T) -> Result<Self, GuidanceError> {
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
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$,
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$ or if the duration is out of
    /// range (see [`MinimumJerk::with_limits`]), and [`GuidanceError::ZeroLength`] if
    /// $q_0 = q_f$ (no axis moves, so there is no fastest duration): the caller is already at the
    /// goal, so hold it rather than treating the goal as a bad parameter.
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
        start: C,
        goal: C,
        max_velocity: Tangent<C>,
        max_acceleration: Tangent<C>,
    ) -> Result<Self, GuidanceError> {
        let (max_path_rate, max_path_acceleration) =
            path_parameter_limits(&displacement(&start, &goal)?, &max_velocity, &max_acceleration)?;
        Self::new(
            start,
            goal,
            MinimumJerk::with_limits(max_path_rate, max_path_acceleration)?,
        )
    }
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy> LinearSegment<C, Trapezoidal<T>>
where
    DefaultAllocator: Allocator<C::Dim>,
    Owned<T, C::Dim>: Copy,
{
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
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$,
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$ or if the duration is out of
    /// range (see [`Trapezoidal::new`]), and [`GuidanceError::ZeroLength`] if $q_0 = q_f$ (no axis
    /// moves, so there is no fastest duration): the caller is already at the goal, so hold it
    /// rather than treating the goal as a bad parameter.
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
    /// // Already at the goal: a repeated command, told apart from a bad limit.
    /// let here = Vector2::new(1.0, 1.0);
    /// assert_eq!(
    ///     LinearSegment::trapezoidal(here, here, Vector2::repeat(1.0), Vector2::repeat(1.0)),
    ///     Err(GuidanceError::ZeroLength),
    /// );
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn trapezoidal(
        start: C,
        goal: C,
        max_velocity: Tangent<C>,
        max_acceleration: Tangent<C>,
    ) -> Result<Self, GuidanceError> {
        let (max_path_rate, max_path_acceleration) =
            path_parameter_limits(&displacement(&start, &goal)?, &max_velocity, &max_acceleration)?;
        Self::new(start, goal, Trapezoidal::new(max_path_rate, max_path_acceleration)?)
    }
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, S: TimeScaling<Scalar = T>> Reference for LinearSegment<C, S>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    type Scalar = T;
    type Setpoint = Setpoint<C>;

    fn duration(&self) -> T {
        self.scaling.duration()
    }

    /// Evaluates $q$, $\dot{q}$ and $\ddot{q}$ at $t$. The position is
    /// [`Configuration::interpolate`], so for a vector or a rotation it is exactly $q_0$ at the
    /// start and exactly $q_f$ (or $-q_f$, the same rotation) at the end.
    fn sample(&self, time: T) -> Result<Setpoint<C>, GuidanceError> {
        let path_parameter = self.scaling.sample(time)?;
        let setpoint = Setpoint::new(
            self.start.interpolate(&self.goal, path_parameter.value),
            self.displacement.scale(path_parameter.rate),
            self.displacement.scale(path_parameter.acceleration),
        );
        if setpoint.is_finite() {
            Ok(setpoint)
        } else {
            Err(GuidanceError::NonFinite)
        }
    }
}

/// Checks both ends and returns $\Delta q = q_f \boxminus q_0$.
fn displacement<C: Configuration>(start: &C, goal: &C) -> Result<Tangent<C>, GuidanceError>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    valid_configuration(start)?;
    valid_configuration(goal)?;
    let displacement = goal.boxminus(start);
    if displacement.iter().all(ComplexField::is_finite) {
        Ok(displacement)
    } else {
        Err(GuidanceError::InvalidParameter)
    }
}

/// Converts per-axis limits to limits on the path parameter, from the axis that needs longest.
///
/// ```math
/// \dot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{v_{\max,j}}{|\Delta q_j|}, \qquad
/// \ddot{s}_{\max} = \min_{j : \Delta q_j \ne 0} \frac{a_{\max,j}}{|\Delta q_j|}
/// ```
///
/// $\Delta q = q_f \boxminus q_0$ is the change along the whole path: $q_f - q_0$ for a vector,
/// the rotation vector $\phi$ for an orientation.
fn path_parameter_limits<T: RealField + Copy, D: DimName>(
    displacement: &OVector<T, D>,
    max_velocity: &OVector<T, D>,
    max_acceleration: &OVector<T, D>,
) -> Result<(T, T), GuidanceError>
where
    DefaultAllocator: Allocator<D>,
{
    let mut limits: Option<(T, T)> = None;
    for ((axis_displacement, axis_max_velocity), axis_max_acceleration) in displacement
        .as_slice()
        .iter()
        .zip(max_velocity.as_slice())
        .zip(max_acceleration.as_slice())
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
    // No axis moves: the caller is already at the goal, however the limits looked.
    let (max_path_rate, max_path_acceleration) = limits.ok_or(GuidanceError::ZeroLength)?;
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
        segment: &LinearSegment<SVector<f64, N>, S>,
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
    fn assert_derivatives_consistent<const N: usize, S: TimeScaling<Scalar = f64>>(
        segment: &LinearSegment<SVector<f64, N>, S>,
    ) {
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

    fn assert_boundaries_exact<const N: usize, S: TimeScaling<Scalar = f64>>(
        segment: &LinearSegment<SVector<f64, N>, S>,
    ) {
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
                GuidanceError::ZeroLength,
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
    fn zero_length_is_distinct_from_a_bad_limit() {
        let here = Vector2::new(1.0, 1.0);
        let limits = Vector2::repeat(1.0);
        assert_eq!(
            LinearSegment::trapezoidal(here, here, limits, limits),
            Err(GuidanceError::ZeroLength)
        );
        assert_eq!(
            LinearSegment::minimum_jerk_with_limits(here, here, limits, limits),
            Err(GuidanceError::ZeroLength)
        );
        // A bad limit is still a bad limit, even with nothing to move.
        assert_eq!(
            LinearSegment::trapezoidal(here, here, Vector2::new(1.0, 0.0), limits),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            LinearSegment::trapezoidal(here, here, Vector2::new(f64::NAN, 1.0), limits),
            Err(GuidanceError::NonFinite)
        );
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

#[cfg(test)]
mod slerp_tests {
    use super::LinearSegment;
    use crate::time_scaling::{TimeScaling, Trapezoidal};
    use crate::{Guidance, GuidanceError, Reference, Sampler, Setpoint};
    use core::f64::consts::PI;
    use estimate::manifold::Manifold;
    use estimate::manifold::so2::So2;
    use estimate::manifold::so3::{Left, Perturbation, Right, So3};
    use nalgebra::{Quaternion, UnitQuaternion, Vector1, Vector3};

    fn start() -> So3<f64, Right> {
        So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(0.3, -0.7, 2.1))
    }

    fn goal() -> So3<f64, Right> {
        So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(-1.2, 0.4, -0.5))
    }

    fn negated<P: Perturbation>(orientation: So3<f64, P>) -> So3<f64, P> {
        So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::from_vector(
            -orientation.unit_quaternion().coords,
        )))
    }

    /// Central differences of the orientation (in the tangent frame) and of the angular velocity
    /// match the angular velocity and acceleration, and the quaternion never flips sign.
    fn assert_derivatives_consistent<P: Perturbation, S: TimeScaling<Scalar = f64>>(
        segment: &LinearSegment<So3<f64, P>, S>,
    ) {
        let step = 1e-6;
        let mut previous = segment.sample(0.0).unwrap().position;
        for index in 1..200_u32 {
            let time = segment.duration() * f64::from(index) / 200.0;
            let (before, now, after) = (
                segment.sample(time - step).unwrap(),
                segment.sample(time).unwrap(),
                segment.sample(time + step).unwrap(),
            );
            let turned = after.position.boxminus(&before.position) / (2.0 * step);
            assert!((turned - now.velocity).amax() < 1e-6, "at {time}");
            let angular_acceleration = (after.velocity - before.velocity) / (2.0 * step);
            if (after.acceleration - before.acceleration).amax() < 1e-9 {
                assert!((angular_acceleration - now.acceleration).amax() < 1e-5, "at {time}");
            }
            assert!(
                previous
                    .unit_quaternion()
                    .coords
                    .dot(&now.position.unit_quaternion().coords)
                    > 0.0,
                "sign flip at {time}"
            );
            previous = now.position;
        }
    }

    #[test]
    fn rejects_quaternions_that_are_not_unit_length() {
        let doubled =
            So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(2.0, 0.0, 0.0, 0.0)));
        assert_eq!(
            LinearSegment::minimum_jerk(doubled, goal(), 1.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            LinearSegment::minimum_jerk(start(), doubled, 1.0),
            Err(GuidanceError::InvalidParameter)
        );
        // Drift of a few ulps, as from a chain of products, is accepted.
        let drifted = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(
            start().unit_quaternion().into_inner() * (1.0 + 4.0 * f64::EPSILON),
        ));
        assert!(LinearSegment::minimum_jerk(drifted, goal(), 1.0).is_ok());
    }

    #[test]
    fn follows_nalgebra_slerp_and_ends_exactly() {
        let segment = LinearSegment::minimum_jerk(start(), goal(), 3.0).unwrap();
        assert!(
            (segment.displacement().norm() - start().unit_quaternion().angle_to(goal().unit_quaternion())).abs()
                < 1e-14
        );
        for index in 0..=100_u32 {
            let time = 3.0 * f64::from(index) / 100.0;
            let path_parameter = segment.scaling().sample(time).unwrap().value;
            let expected = start()
                .unit_quaternion()
                .slerp(goal().unit_quaternion(), path_parameter);
            assert!(
                segment
                    .sample(time)
                    .unwrap()
                    .position
                    .unit_quaternion()
                    .angle_to(&expected)
                    < 1e-14
            );
        }
        assert_eq!(segment.sample(-1.0).unwrap(), Setpoint::hold(start()));
        assert_eq!(segment.sample(0.0).unwrap(), Setpoint::hold(start()));
        assert_eq!(segment.sample(3.0).unwrap(), Setpoint::hold(goal()));
        assert_eq!(segment.sample(f64::MAX).unwrap(), Setpoint::hold(goal()));
        assert_eq!(segment.sample(f64::NAN), Err(GuidanceError::NonFinite));
        assert_derivatives_consistent(&segment);
    }

    #[test]
    fn rates_are_constant_in_the_body_frame_and_the_fixed_frame() {
        let segment = LinearSegment::minimum_jerk(start(), goal(), 2.0).unwrap();
        let axis = segment.displacement().normalize();
        let fixed_axis = start().unit_quaternion() * axis;
        for index in 1..100_u32 {
            let sample = segment.sample(2.0 * f64::from(index) / 100.0).unwrap();
            let body_rate = sample.velocity.norm();
            assert!((sample.velocity - axis * body_rate).amax() < 1e-14);
            assert!((sample.position.unit_quaternion() * sample.velocity - fixed_axis * body_rate).amax() < 1e-14);
        }
    }

    #[test]
    fn left_perturbation_uses_world_frame_rates_along_the_same_geodesic() {
        let left_start = So3::<f64, Left>::from_unit_quaternion(*start().unit_quaternion());
        let left_goal = So3::<f64, Left>::from_unit_quaternion(*goal().unit_quaternion());
        let right = LinearSegment::minimum_jerk(start(), goal(), 2.0).unwrap();
        let left = LinearSegment::minimum_jerk(left_start, left_goal, 2.0).unwrap();
        assert_derivatives_consistent(&left);
        for index in 0..=20_u32 {
            let time = 2.0 * f64::from(index) / 20.0;
            let (right_sample, left_sample) = (right.sample(time).unwrap(), left.sample(time).unwrap());
            assert!(
                right_sample
                    .position
                    .unit_quaternion()
                    .angle_to(left_sample.position.unit_quaternion())
                    < 1e-14
            );
            assert!(
                (right_sample.position.unit_quaternion() * right_sample.velocity - left_sample.velocity).amax() < 1e-14
            );
        }
    }

    #[test]
    fn takes_the_short_way_from_either_sign_of_the_goal() {
        let near = LinearSegment::minimum_jerk(start(), goal(), 1.0).unwrap();
        let far = LinearSegment::minimum_jerk(start(), negated(goal()), 1.0).unwrap();
        assert_eq!(near.displacement(), far.displacement());
        // One of the two signs is on the far hemisphere, and that segment ends at its negation.
        let (aligned, flipped) = if start().unit_quaternion().coords.dot(&goal().unit_quaternion().coords) >= 0.0 {
            (near, far)
        } else {
            (far, near)
        };
        assert_eq!(aligned.sample(1.0).unwrap().position, *aligned.goal());
        assert_eq!(flipped.sample(1.0).unwrap().position, negated(*flipped.goal()));
        for index in 0..=50_u32 {
            let time = f64::from(index) / 50.0;
            assert_eq!(near.sample(time).unwrap(), far.sample(time).unwrap());
        }
        assert_derivatives_consistent(&flipped);
    }

    #[test]
    fn half_turns_and_tiny_turns_are_accurate() {
        let half_turn: So3<f64, Right> = So3::from_axis_radians(&Vector3::y_axis(), PI);
        let segment = LinearSegment::minimum_jerk(So3::identity(), half_turn, 1.0).unwrap();
        assert!((segment.displacement().norm() - PI).abs() < 1e-15);
        assert!(
            segment
                .sample(1.0)
                .unwrap()
                .position
                .unit_quaternion()
                .angle_to(half_turn.unit_quaternion())
                < 1e-15
        );
        assert_derivatives_consistent(&segment);

        let tiny = Vector3::new(1e-12, -2e-12, 0.0);
        let segment = LinearSegment::minimum_jerk(start(), start().boxplus(&tiny), 1.0).unwrap();
        let relative_error = (segment.displacement() - tiny).norm() / 2.2e-12;
        assert!(relative_error < 1e-3, "{relative_error}");
    }

    #[test]
    fn the_same_rotation_holds_still() {
        for goal in [start(), negated(start())] {
            let segment = LinearSegment::minimum_jerk(start(), goal, 1.0).unwrap();
            assert_eq!(segment.displacement(), &Vector3::zeros());
            for time in [0.0, 0.3, 0.5, 0.7, 1.0] {
                let sample = segment.sample(time).unwrap();
                assert!(sample.position.unit_quaternion().angle_to(start().unit_quaternion()) < 1e-15);
                assert_eq!(sample.velocity, Vector3::zeros());
            }
            let limits = Vector3::repeat(1.0);
            assert_eq!(
                LinearSegment::trapezoidal(start(), goal, limits, limits),
                Err(GuidanceError::ZeroLength)
            );
            assert_eq!(
                LinearSegment::minimum_jerk_with_limits(start(), goal, limits, limits),
                Err(GuidanceError::ZeroLength)
            );
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let corrupt = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
            f64::NAN,
            0.0,
            0.0,
            0.0,
        )));
        assert_eq!(
            LinearSegment::minimum_jerk(corrupt, goal(), 1.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            LinearSegment::minimum_jerk(start(), corrupt, 1.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            LinearSegment::minimum_jerk(start(), goal(), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        let limits = Vector3::repeat(1.0);
        for bad in [Vector3::new(1.0, 0.0, 1.0), Vector3::new(1.0, -1.0, 1.0)] {
            assert_eq!(
                LinearSegment::trapezoidal(start(), goal(), bad, limits),
                Err(GuidanceError::InvalidParameter)
            );
            assert_eq!(
                LinearSegment::trapezoidal(start(), goal(), limits, bad),
                Err(GuidanceError::InvalidParameter)
            );
        }
        let infinite = Vector3::new(1.0, f64::INFINITY, 1.0);
        assert_eq!(
            LinearSegment::minimum_jerk_with_limits(start(), goal(), infinite, limits),
            Err(GuidanceError::NonFinite)
        );
    }

    /// Samples `segment` densely and returns the largest share of each limit used, over the
    /// three body axes: $\max_j |\omega_j| / \omega_{\max,j}$ and the same for $\dot{\omega}$.
    fn limit_use<S: TimeScaling<Scalar = f64>>(
        segment: &LinearSegment<So3<f64, Right>, S>,
        max_velocity: &Vector3<f64>,
        max_acceleration: &Vector3<f64>,
    ) -> (f64, f64) {
        let (mut peak_velocity, mut peak_acceleration) = (Vector3::<f64>::zeros(), Vector3::<f64>::zeros());
        for index in 0..=10_000_u32 {
            let setpoint = segment
                .sample(segment.duration() * f64::from(index) / 10_000.0)
                .unwrap();
            peak_velocity = peak_velocity.sup(&setpoint.velocity.abs());
            peak_acceleration = peak_acceleration.sup(&setpoint.acceleration.abs());
        }
        (
            peak_velocity.component_div(max_velocity).max(),
            peak_acceleration.component_div(max_acceleration).max(),
        )
    }

    #[test]
    fn per_axis_limits_bound_each_body_rate() {
        let (max_velocity, max_acceleration) = (Vector3::new(0.4, 1.0, 2.0), Vector3::new(0.3, 3.0, 1.0));
        let trapezoidal = LinearSegment::trapezoidal(start(), goal(), max_velocity, max_acceleration).unwrap();
        let minimum_jerk =
            LinearSegment::minimum_jerk_with_limits(start(), goal(), max_velocity, max_acceleration).unwrap();
        for (velocity_use, acceleration_use) in [
            limit_use(&trapezoidal, &max_velocity, &max_acceleration),
            limit_use(&minimum_jerk, &max_velocity, &max_acceleration),
        ] {
            assert!(velocity_use <= 1.0 + 1e-12 && acceleration_use <= 1.0 + 1e-12);
            // The binding axis reaches a limit (to within the sampling grid).
            assert!(
                velocity_use.max(acceleration_use) > 0.999,
                "{velocity_use} {acceleration_use}"
            );
        }
        assert_derivatives_consistent(&trapezoidal);
    }

    #[test]
    fn sampler_plays_a_rotation_back() {
        let mut sampler = Sampler::new(
            LinearSegment::trapezoidal(start(), goal(), Vector3::repeat(1.0), Vector3::repeat(2.0)).unwrap(),
        );
        assert_eq!(sampler.update(&(), 0.01).unwrap(), Setpoint::hold(start()));
        let moving = sampler.update(&(), 0.5).unwrap();
        assert!(moving.velocity.norm() > 0.0);
        assert_eq!(sampler.update(&(), 100.0).unwrap(), Setpoint::hold(goal()));
        assert!(sampler.is_complete());
    }

    #[test]
    fn so2_segment_turns_across_the_wrap() {
        let start = So2::from_radians(PI - 0.2);
        let goal = So2::from_radians(-PI + 0.2);
        let segment = LinearSegment::trapezoidal(start, goal, Vector1::new(0.5), Vector1::new(1.0)).unwrap();
        assert!((segment.displacement().x - 0.4).abs() < 1e-14);
        assert_eq!(segment.sample(0.0).unwrap(), Setpoint::hold(start));
        assert_eq!(segment.sample(segment.duration()).unwrap(), Setpoint::hold(goal));
        let middle = segment.sample(segment.duration() / 2.0).unwrap();
        assert!((middle.position.radians().abs() - PI).abs() < 1e-12);
        assert!(middle.velocity.x > 0.0);
    }

    #[test]
    fn works_in_f32() {
        let goal: So3<f32, Right> = So3::from_rotation_vector(&Vector3::new(0.0_f32, 0.0, 1.0));
        let segment = LinearSegment::minimum_jerk(So3::identity(), goal, 1.0).unwrap();
        assert!((segment.sample(0.5).unwrap().position.unit_quaternion().angle() - 0.5).abs() < 1e-6);
        assert_eq!(segment.sample(1.0).unwrap(), Setpoint::hold(goal));
        let scaling = Trapezoidal::new(1.0_f32, 1.0).unwrap();
        assert!(LinearSegment::new(So3::identity(), goal, scaling).is_ok());
    }
}
