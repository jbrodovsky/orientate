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
//! # Orientation
//!
//! A [`SlerpSegment`] does the same on $SO(3)$: it turns from $q_0$ to $q_f$ about the fixed
//! axis of the shortest rotation, $\phi = \operatorname{Log}(q_0^{-1} \otimes q_f)$, and
//! returns an [`OrientationSetpoint`]. Its per-axis limits are on body rates, with $\phi$ in
//! place of $\Delta q$.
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

use nalgebra::{Quaternion, RealField, SVector, UnitQuaternion, Vector3};

use crate::reference::Reference;
use crate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal, constant};
use crate::validate::{finite, finite_vector, positive};
use crate::{GuidanceError, OrientationSetpoint, Setpoint};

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
            path_parameter_limits(&displacement(&start, &goal)?, &max_velocity, &max_acceleration)?;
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
            path_parameter_limits(&displacement(&start, &goal)?, &max_velocity, &max_acceleration)?;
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

/// A rest-to-rest rotation from $q_0$ to $q_f$ about a fixed axis, along a time scaling.
///
/// The rotation is the shortest one, the geodesic on $SO(3)$, so this is slerp moved along
/// $s(t)$. With the rotation vector $\phi = \operatorname{Log}(q_0^{-1} \otimes q_f)$, whose
/// angle $\lVert \phi \rVert$ is at most $\pi$:
///
/// ```math
/// q(t) = q_0 \otimes \operatorname{Exp}\left( \phi \, s(t) \right), \qquad
/// \omega(t) = \phi \, \dot{s}(t), \qquad
/// \dot{\omega}(t) = \phi \, \ddot{s}(t)
/// ```
///
/// $\phi$ is in the body frame, and since the body turns about $\phi$ itself it stays the same
/// vector in the body frame throughout; so do the angular velocity and acceleration, given in
/// the body frame as [`OrientationSetpoint`] defines them. Per-axis limits are therefore on body
/// rates, and convert to path-parameter limits exactly as for [`LinearSegment`], with $\phi$ for
/// $\Delta q$.
///
/// A unit quaternion and its negation are the same rotation. If $q_f$ lies on the far
/// hemisphere from $q_0$, the segment ends at $-q_f$ instead, so the quaternion it returns
/// stays continuous. Either way the end is exact: the sample at $T$ is $q_f$ or $-q_f$ bit for
/// bit, and the sample at $0$ is $q_0$.
///
/// # Invariant
///
/// $q_0$, $q_f$ and $\phi$ are finite, and so are $\lVert \phi \rVert_\infty \dot{s}_{\text{peak}}$
/// and $\lVert \phi \rVert_\infty \ddot{s}_{\text{peak}}$, so every sample is finite.
///
/// # Examples
///
/// A quarter turn in yaw, then a check that the body ends up where it should:
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use nalgebra::{UnitQuaternion, Vector3};
/// use orientate::{GuidanceError, OrientationSetpoint, Reference, SlerpSegment};
///
/// let level = UnitQuaternion::identity();
/// let yawed = UnitQuaternion::from_euler_angles(0.0, 0.0, FRAC_PI_2);
/// let segment = SlerpSegment::minimum_jerk(level, yawed, 2.0)?;
///
/// let middle = segment.sample(1.0)?;
/// assert!((middle.orientation.euler_angles().2 - FRAC_PI_2 / 2.0).abs() < 1e-15);
/// // Turning about z at the minimum-jerk peak rate, 15 / 8 of the average.
/// assert!((middle.angular_velocity - Vector3::z() * (FRAC_PI_2 / 2.0 * 15.0 / 8.0)).norm() < 1e-15);
/// assert_eq!(segment.sample(2.0)?, OrientationSetpoint::hold(yawed));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlerpSegment<T: RealField + Copy, S> {
    start: UnitQuaternion<T>,
    goal: UnitQuaternion<T>,
    /// $q_f$ or $-q_f$, whichever is on $q_0$'s hemisphere: where the quaternion path ends.
    end: UnitQuaternion<T>,
    rotation: Vector3<T>,
    scaling: S,
}

impl<T: RealField + Copy, S: TimeScaling<Scalar = T>> SlerpSegment<T, S> {
    /// Creates a rotation that moves along any time scaling.
    ///
    /// # Arguments
    ///
    /// * `start` - The start orientation $q_0$.
    /// * `goal` - The goal orientation $q_f$.
    /// * `scaling` - The time scaling $s(t)$; its duration is the segment's.
    ///
    /// # Returns
    ///
    /// The checked segment.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `start` or `goal` contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `start` or `goal` is not unit length (to within
    /// $\sqrt{\epsilon}$, as a quaternion built with `new_unchecked` may not be), if the scaling's
    /// duration is not finite and $> 0$, or if the peak angular velocity $\lVert \phi \rVert_\infty \dot{s}_{\text{peak}}$ or
    /// acceleration $\lVert \phi \rVert_\infty \ddot{s}_{\text{peak}}$ overflows.
    ///
    /// # Examples
    ///
    /// The per-axis constructors bound each body rate. To bound the magnitude
    /// $\lVert \omega \rVert$ instead, divide the limits by the rotation angle and build the
    /// scaling directly:
    ///
    /// ```
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::time_scaling::Trapezoidal;
    /// use orientate::{GuidanceError, Reference, SlerpSegment};
    ///
    /// let start = UnitQuaternion::<f64>::identity();
    /// let goal = UnitQuaternion::from_scaled_axis(Vector3::new(1.0, 1.0, 1.0));
    /// let angle = start.angle_to(&goal);
    /// let (max_rate, max_acceleration) = (0.5, 1.0); // rad/s, rad/s^2
    /// let scaling = Trapezoidal::new(max_rate / angle, max_acceleration / angle)?;
    /// let segment = SlerpSegment::new(start, goal, scaling)?;
    /// let cruise = segment.sample(segment.duration() / 2.0)?;
    /// assert!((cruise.angular_velocity.norm() - max_rate).abs() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(start: UnitQuaternion<T>, goal: UnitQuaternion<T>, scaling: S) -> Result<Self, GuidanceError> {
        let (rotation, end) = rotation(&start, &goal)?;
        let largest_axis = rotation.amax();
        let duration_valid = positive(scaling.duration()).is_ok();
        let peaks_finite = finite(largest_axis * scaling.peak_rate()).is_ok()
            && finite(largest_axis * scaling.peak_acceleration()).is_ok();
        if !(duration_valid && peaks_finite) {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            start,
            goal,
            end,
            rotation,
            scaling,
        })
    }

    /// The start orientation.
    ///
    /// # Returns
    ///
    /// $q_0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::UnitQuaternion;
    /// use orientate::{GuidanceError, SlerpSegment};
    ///
    /// let start = UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3);
    /// let segment = SlerpSegment::minimum_jerk(start, UnitQuaternion::identity(), 1.0)?;
    /// assert_eq!(segment.start(), &start);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn start(&self) -> &UnitQuaternion<T> {
        &self.start
    }

    /// The goal orientation, as given.
    ///
    /// # Returns
    ///
    /// $q_f$. The segment ends at $q_f$ or at $-q_f$, the same rotation (see [`SlerpSegment`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::UnitQuaternion;
    /// use orientate::{GuidanceError, SlerpSegment};
    ///
    /// let goal = UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3);
    /// let segment = SlerpSegment::minimum_jerk(UnitQuaternion::identity(), goal, 1.0)?;
    /// assert_eq!(segment.goal(), &goal);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn goal(&self) -> &UnitQuaternion<T> {
        &self.goal
    }

    /// The rotation from start to goal, as a rotation vector in the body frame.
    ///
    /// # Returns
    ///
    /// $\phi = \operatorname{Log}(q_0^{-1} \otimes q_f)$: the axis times the angle, with
    /// $\lVert \phi \rVert \le \pi$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::{GuidanceError, SlerpSegment};
    ///
    /// let goal = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.5, 0.0));
    /// let segment = SlerpSegment::minimum_jerk(UnitQuaternion::identity(), goal, 1.0)?;
    /// assert!((segment.rotation() - Vector3::new(0.0, 0.5, 0.0)).norm() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn rotation(&self) -> &Vector3<T> {
        &self.rotation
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
    /// use nalgebra::UnitQuaternion;
    /// use orientate::time_scaling::TimeScaling;
    /// use orientate::{GuidanceError, SlerpSegment};
    ///
    /// let goal = UnitQuaternion::from_euler_angles(0.0, 0.0, 1.0);
    /// let segment = SlerpSegment::minimum_jerk(UnitQuaternion::identity(), goal, 4.0)?;
    /// assert_eq!(segment.scaling().duration(), 4.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn scaling(&self) -> &S {
        &self.scaling
    }
}

impl<T: RealField + Copy> SlerpSegment<T, MinimumJerk<T>> {
    /// Creates a minimum-jerk rotation with a given duration.
    ///
    /// # Arguments
    ///
    /// * `start` - The start orientation $q_0$.
    /// * `goal` - The goal orientation $q_f$.
    /// * `duration` - The duration $T > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// The segment along [`MinimumJerk`].
    ///
    /// # Errors
    ///
    /// As [`MinimumJerk::new`] for the duration, and as [`SlerpSegment::new`] for the
    /// orientations.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::{GuidanceError, Reference, SlerpSegment};
    ///
    /// let goal = UnitQuaternion::from_scaled_axis(Vector3::new(0.3_f64, 0.0, 0.0));
    /// let segment = SlerpSegment::minimum_jerk(UnitQuaternion::identity(), goal, 1.0)?;
    /// // Halfway in time is halfway in angle, with zero angular acceleration.
    /// let middle = segment.sample(0.5)?;
    /// assert!((middle.orientation.angle() - 0.15).abs() < 1e-15);
    /// assert_eq!(middle.angular_acceleration, Vector3::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn minimum_jerk(start: UnitQuaternion<T>, goal: UnitQuaternion<T>, duration: T) -> Result<Self, GuidanceError> {
        Self::new(start, goal, MinimumJerk::new(duration)?)
    }

    /// Creates the fastest minimum-jerk rotation within per-axis body-rate limits.
    ///
    /// The limits on the path parameter come from the body axis that needs longest, as for
    /// [`LinearSegment::minimum_jerk_with_limits`] with $\phi$ for $\Delta q$, then
    /// [`MinimumJerk::with_limits`] gives the duration.
    ///
    /// # Arguments
    ///
    /// * `start` - The start orientation $q_0$.
    /// * `goal` - The goal orientation $q_f$.
    /// * `max_angular_velocity` - The limit $\omega_{\max,j} > 0$ on each body rate
    ///   $|\omega_j|$, in rad/s.
    /// * `max_angular_acceleration` - The limit $\dot{\omega}_{\max,j} > 0$ on each
    ///   $|\dot{\omega}_j|$, in rad/s$^2$.
    ///
    /// # Returns
    ///
    /// The segment with the shortest duration in which no body rate exceeds its limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$, if $q_0$ or $q_f$ is not unit
    /// length (as for [`SlerpSegment::new`]), if $q_0$ and $q_f$ are the same rotation (so there is no fastest duration), or if the duration is out of range (see
    /// [`MinimumJerk::with_limits`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::{GuidanceError, Reference, SlerpSegment};
    ///
    /// // 1.5 rad of roll at up to 1 rad/s: T = 15 * 1.5 / (8 * 1).
    /// let goal = UnitQuaternion::from_scaled_axis(Vector3::new(1.5, 0.0, 0.0));
    /// let segment = SlerpSegment::minimum_jerk_with_limits(
    ///     UnitQuaternion::<f64>::identity(),
    ///     goal,
    ///     Vector3::new(1.0, 0.5, 0.5),
    ///     Vector3::repeat(100.0),
    /// )?;
    /// assert!((segment.duration() - 2.8125).abs() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn minimum_jerk_with_limits(
        start: UnitQuaternion<T>,
        goal: UnitQuaternion<T>,
        max_angular_velocity: Vector3<T>,
        max_angular_acceleration: Vector3<T>,
    ) -> Result<Self, GuidanceError> {
        let (rotation, _) = rotation(&start, &goal)?;
        let (max_path_rate, max_path_acceleration) =
            path_parameter_limits(&rotation, &max_angular_velocity, &max_angular_acceleration)?;
        Self::new(
            start,
            goal,
            MinimumJerk::with_limits(max_path_rate, max_path_acceleration)?,
        )
    }
}

impl<T: RealField + Copy> SlerpSegment<T, Trapezoidal<T>> {
    /// Creates the fastest trapezoidal-rate rotation within per-axis body-rate limits.
    ///
    /// The limits on the path parameter come from the body axis that needs longest, as for
    /// [`LinearSegment::trapezoidal`] with $\phi$ for $\Delta q$, then [`Trapezoidal::new`] gives
    /// the profile: that axis reaches its rate limit, or its acceleration limit if the rotation
    /// is too short to cruise.
    ///
    /// # Arguments
    ///
    /// * `start` - The start orientation $q_0$.
    /// * `goal` - The goal orientation $q_f$.
    /// * `max_angular_velocity` - The limit $\omega_{\max,j} > 0$ on each body rate
    ///   $|\omega_j|$, in rad/s.
    /// * `max_angular_acceleration` - The limit $\dot{\omega}_{\max,j} > 0$ on each
    ///   $|\dot{\omega}_j|$, in rad/s$^2$.
    ///
    /// # Returns
    ///
    /// The segment with the shortest duration in which no body rate exceeds its limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$, if $q_0$ or $q_f$ is not unit
    /// length (as for [`SlerpSegment::new`]), if $q_0$ and $q_f$ are the same rotation (so there is no fastest duration), or if the duration is out of range (see
    /// [`Trapezoidal::new`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::{GuidanceError, Reference, SlerpSegment};
    ///
    /// // A half turn in yaw at up to 1 rad/s and 1 rad/s^2: the yaw rate cruises at its limit.
    /// let goal = UnitQuaternion::from_euler_angles(0.0, 0.0, PI);
    /// let segment = SlerpSegment::trapezoidal(
    ///     UnitQuaternion::identity(),
    ///     goal,
    ///     Vector3::repeat(1.0),
    ///     Vector3::repeat(1.0),
    /// )?;
    /// assert!((segment.duration() - (PI + 1.0)).abs() < 1e-12);
    /// let cruise = segment.sample(segment.duration() / 2.0)?;
    /// assert!((cruise.angular_velocity - Vector3::z()).norm() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn trapezoidal(
        start: UnitQuaternion<T>,
        goal: UnitQuaternion<T>,
        max_angular_velocity: Vector3<T>,
        max_angular_acceleration: Vector3<T>,
    ) -> Result<Self, GuidanceError> {
        let (rotation, _) = rotation(&start, &goal)?;
        let (max_path_rate, max_path_acceleration) =
            path_parameter_limits(&rotation, &max_angular_velocity, &max_angular_acceleration)?;
        Self::new(start, goal, Trapezoidal::new(max_path_rate, max_path_acceleration)?)
    }
}

impl<T: RealField + Copy, S: TimeScaling<Scalar = T>> Reference for SlerpSegment<T, S> {
    type Scalar = T;
    type Setpoint = OrientationSetpoint<T>;

    fn duration(&self) -> T {
        self.scaling.duration()
    }

    /// Evaluates $q$, $\omega$ and $\dot{\omega}$ at $t$. The orientation is computed from the
    /// nearer end, $q_0 \otimes \operatorname{Exp}(\phi s)$ for $s \le \tfrac{1}{2}$ and
    /// $q_{\text{end}} \otimes \operatorname{Exp}(\phi (s - 1))$ after, so it is exactly $q_0$
    /// at the start and exactly the end quaternion ($\pm q_f$) at the end.
    fn sample(&self, time: T) -> Result<OrientationSetpoint<T>, GuidanceError> {
        let path_parameter = self.scaling.sample(time)?;
        let orientation = if path_parameter.value <= constant::<T>(0.5) {
            self.start * UnitQuaternion::from_scaled_axis(self.rotation * path_parameter.value)
        } else {
            self.end * UnitQuaternion::from_scaled_axis(self.rotation * (path_parameter.value - T::one()))
        };
        let setpoint = OrientationSetpoint::new(
            orientation,
            self.rotation * path_parameter.rate,
            self.rotation * path_parameter.acceleration,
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

/// Checks both orientations and returns the shortest rotation between them and where the
/// quaternion path ends.
///
/// ```math
/// \phi = \operatorname{Log}(q_0^{-1} \otimes q_f), \qquad
/// q_{\text{end}} = \begin{cases} q_f & w \ge 0 \\ -q_f & w < 0 \end{cases}
/// ```
///
/// where $w$ is the scalar part of $q_0^{-1} \otimes q_f$. nalgebra's `scaled_axis` takes the
/// same branch, $\lVert \phi \rVert = 2 \operatorname{atan2}(\lVert v \rVert, |w|) \le \pi$,
/// which stays accurate for small angles.
fn rotation<T: RealField + Copy>(
    start: &UnitQuaternion<T>,
    goal: &UnitQuaternion<T>,
) -> Result<(Vector3<T>, UnitQuaternion<T>), GuidanceError> {
    for orientation in [start, goal] {
        finite_vector(&orientation.coords)?;
        unit_norm(orientation)?;
    }
    let relative = start.inverse() * goal;
    let rotation = relative.scaled_axis();
    finite_vector(&rotation).map_err(|_| GuidanceError::InvalidParameter)?;
    let end = if relative.scalar() < T::zero() {
        UnitQuaternion::new_unchecked(Quaternion::from_vector(-goal.coords))
    } else {
        *goal
    };
    Ok((rotation, end))
}

/// Checks that a quaternion is a rotation: unit length to within $\sqrt{\epsilon}$.
///
/// ```math
/// \left| \lVert q \rVert - 1 \right| \le \sqrt{\epsilon}
/// ```
///
/// `UnitQuaternion::new_unchecked`, and nalgebra's own `Unit` deserializer, wrap a quaternion of
/// any norm, and one that is not unit length scales every vector it rotates. The tolerance allows
/// the drift of a long chain of products.
fn unit_norm<T: RealField + Copy>(orientation: &UnitQuaternion<T>) -> Result<(), GuidanceError> {
    let tolerance = T::default_epsilon().sqrt();
    if (orientation.coords.norm() - T::one()).abs() <= tolerance {
        Ok(())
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
/// $\Delta q$ is the change along the whole path: $q_f - q_0$ for a line, $\phi$ for a rotation.
fn path_parameter_limits<T: RealField + Copy, const N: usize>(
    displacement: &SVector<T, N>,
    max_velocity: &SVector<T, N>,
    max_acceleration: &SVector<T, N>,
) -> Result<(T, T), GuidanceError> {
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

#[cfg(test)]
mod slerp_tests {
    use super::SlerpSegment;
    use crate::time_scaling::{TimeScaling, Trapezoidal};
    use crate::{Guidance, GuidanceError, OrientationSetpoint, Reference, Sampler};
    use core::f64::consts::PI;
    use nalgebra::{Quaternion, UnitQuaternion, Vector3};

    fn start() -> UnitQuaternion<f64> {
        UnitQuaternion::from_euler_angles(0.3, -0.7, 2.1)
    }

    fn goal() -> UnitQuaternion<f64> {
        UnitQuaternion::from_euler_angles(-1.2, 0.4, -0.5)
    }

    fn negated(orientation: UnitQuaternion<f64>) -> UnitQuaternion<f64> {
        UnitQuaternion::new_unchecked(Quaternion::from_vector(-orientation.coords))
    }

    /// Central differences of the orientation (in the body frame) and of the angular velocity
    /// match the angular velocity and acceleration, and the quaternion never flips sign.
    fn assert_derivatives_consistent<S: TimeScaling<Scalar = f64>>(segment: &SlerpSegment<f64, S>) {
        let step = 1e-6;
        let mut previous = segment.sample(0.0).unwrap().orientation;
        for index in 1..200_u32 {
            let time = segment.duration() * f64::from(index) / 200.0;
            let (before, now, after) = (
                segment.sample(time - step).unwrap(),
                segment.sample(time).unwrap(),
                segment.sample(time + step).unwrap(),
            );
            let turned = (before.orientation.inverse() * after.orientation).scaled_axis() / (2.0 * step);
            assert!((turned - now.angular_velocity).amax() < 1e-6, "at {time}");
            let angular_acceleration = (after.angular_velocity - before.angular_velocity) / (2.0 * step);
            if (after.angular_acceleration - before.angular_acceleration).amax() < 1e-9 {
                assert!(
                    (angular_acceleration - now.angular_acceleration).amax() < 1e-5,
                    "at {time}"
                );
            }
            assert!(
                previous.coords.dot(&now.orientation.coords) > 0.0,
                "sign flip at {time}"
            );
            previous = now.orientation;
        }
    }

    #[test]
    fn rejects_quaternions_that_are_not_unit_length() {
        let doubled = UnitQuaternion::new_unchecked(Quaternion::new(2.0, 0.0, 0.0, 0.0));
        assert_eq!(
            SlerpSegment::minimum_jerk(doubled, goal(), 1.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            SlerpSegment::minimum_jerk(start(), doubled, 1.0),
            Err(GuidanceError::InvalidParameter)
        );
        // Drift of a few ulps, as from a chain of products, is accepted.
        let drifted = UnitQuaternion::new_unchecked(start().into_inner() * (1.0 + 4.0 * f64::EPSILON));
        assert!(SlerpSegment::minimum_jerk(drifted, goal(), 1.0).is_ok());
    }

    #[test]
    fn follows_nalgebra_slerp_and_ends_exactly() {
        let segment = SlerpSegment::minimum_jerk(start(), goal(), 3.0).unwrap();
        assert!((segment.rotation().norm() - start().angle_to(&goal())).abs() < 1e-14);
        for index in 0..=100_u32 {
            let time = 3.0 * f64::from(index) / 100.0;
            let path_parameter = segment.scaling().sample(time).unwrap().value;
            let expected = start().slerp(&goal(), path_parameter);
            assert!(segment.sample(time).unwrap().orientation.angle_to(&expected) < 1e-14);
        }
        assert_eq!(segment.sample(-1.0).unwrap(), OrientationSetpoint::hold(start()));
        assert_eq!(segment.sample(0.0).unwrap(), OrientationSetpoint::hold(start()));
        assert_eq!(segment.sample(3.0).unwrap(), OrientationSetpoint::hold(goal()));
        assert_eq!(segment.sample(f64::MAX).unwrap(), OrientationSetpoint::hold(goal()));
        assert_eq!(segment.sample(f64::NAN), Err(GuidanceError::NonFinite));
        assert_derivatives_consistent(&segment);
    }

    #[test]
    fn rates_are_constant_in_the_body_frame_and_the_fixed_frame() {
        let segment = SlerpSegment::minimum_jerk(start(), goal(), 2.0).unwrap();
        let axis = segment.rotation().normalize();
        let fixed_axis = start() * axis;
        for index in 1..100_u32 {
            let sample = segment.sample(2.0 * f64::from(index) / 100.0).unwrap();
            let body_rate = sample.angular_velocity.norm();
            assert!((sample.angular_velocity - axis * body_rate).amax() < 1e-14);
            assert!((sample.orientation * sample.angular_velocity - fixed_axis * body_rate).amax() < 1e-14);
        }
    }

    #[test]
    fn takes_the_short_way_from_either_sign_of_the_goal() {
        let near = SlerpSegment::minimum_jerk(start(), goal(), 1.0).unwrap();
        let far = SlerpSegment::minimum_jerk(start(), negated(goal()), 1.0).unwrap();
        assert_eq!(near.rotation(), far.rotation());
        // One of the two signs is on the far hemisphere, and that segment ends at its negation.
        let (aligned, flipped) = if start().coords.dot(&goal().coords) >= 0.0 {
            (near, far)
        } else {
            (far, near)
        };
        assert_eq!(aligned.sample(1.0).unwrap().orientation, *aligned.goal());
        assert_eq!(flipped.sample(1.0).unwrap().orientation, negated(*flipped.goal()));
        for index in 0..=50_u32 {
            let time = f64::from(index) / 50.0;
            assert_eq!(near.sample(time).unwrap(), far.sample(time).unwrap());
        }
        assert_derivatives_consistent(&flipped);
    }

    #[test]
    fn half_turns_and_tiny_turns_are_accurate() {
        let half_turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), PI);
        let segment = SlerpSegment::minimum_jerk(UnitQuaternion::identity(), half_turn, 1.0).unwrap();
        assert!((segment.rotation().norm() - PI).abs() < 1e-15);
        assert!(segment.sample(1.0).unwrap().orientation.angle_to(&half_turn) < 1e-15);
        assert_derivatives_consistent(&segment);

        let tiny = UnitQuaternion::from_scaled_axis(Vector3::new(1e-12, -2e-12, 0.0));
        let segment = SlerpSegment::minimum_jerk(start(), start() * tiny, 1.0).unwrap();
        let relative_error = (segment.rotation() - Vector3::new(1e-12, -2e-12, 0.0)).norm() / 2.2e-12;
        assert!(relative_error < 1e-3, "{relative_error}");
    }

    #[test]
    fn the_same_rotation_holds_still() {
        for goal in [start(), negated(start())] {
            let segment = SlerpSegment::minimum_jerk(start(), goal, 1.0).unwrap();
            assert_eq!(segment.rotation(), &Vector3::zeros());
            for time in [0.0, 0.3, 0.5, 0.7, 1.0] {
                let sample = segment.sample(time).unwrap();
                assert!(sample.orientation.angle_to(&start()) < 1e-15);
                assert_eq!(sample.angular_velocity, Vector3::zeros());
            }
            let limits = Vector3::repeat(1.0);
            assert_eq!(
                SlerpSegment::trapezoidal(start(), goal, limits, limits),
                Err(GuidanceError::InvalidParameter)
            );
            assert_eq!(
                SlerpSegment::minimum_jerk_with_limits(start(), goal, limits, limits),
                Err(GuidanceError::InvalidParameter)
            );
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let corrupt = UnitQuaternion::new_unchecked(Quaternion::new(f64::NAN, 0.0, 0.0, 0.0));
        assert_eq!(
            SlerpSegment::minimum_jerk(corrupt, goal(), 1.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            SlerpSegment::minimum_jerk(start(), corrupt, 1.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            SlerpSegment::minimum_jerk(start(), goal(), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        let limits = Vector3::repeat(1.0);
        for bad in [Vector3::new(1.0, 0.0, 1.0), Vector3::new(1.0, -1.0, 1.0)] {
            assert_eq!(
                SlerpSegment::trapezoidal(start(), goal(), bad, limits),
                Err(GuidanceError::InvalidParameter)
            );
            assert_eq!(
                SlerpSegment::trapezoidal(start(), goal(), limits, bad),
                Err(GuidanceError::InvalidParameter)
            );
        }
        let infinite = Vector3::new(1.0, f64::INFINITY, 1.0);
        assert_eq!(
            SlerpSegment::minimum_jerk_with_limits(start(), goal(), infinite, limits),
            Err(GuidanceError::NonFinite)
        );
    }

    /// Samples `segment` densely and returns the largest share of each limit used, over the
    /// three body axes: $\max_j |\omega_j| / \omega_{\max,j}$ and the same for $\dot{\omega}$.
    fn limit_use<S: TimeScaling<Scalar = f64>>(
        segment: &SlerpSegment<f64, S>,
        max_velocity: &Vector3<f64>,
        max_acceleration: &Vector3<f64>,
    ) -> (f64, f64) {
        let (mut peak_velocity, mut peak_acceleration) = (Vector3::<f64>::zeros(), Vector3::<f64>::zeros());
        for index in 0..=10_000_u32 {
            let setpoint = segment
                .sample(segment.duration() * f64::from(index) / 10_000.0)
                .unwrap();
            peak_velocity = peak_velocity.sup(&setpoint.angular_velocity.abs());
            peak_acceleration = peak_acceleration.sup(&setpoint.angular_acceleration.abs());
        }
        (
            peak_velocity.component_div(max_velocity).max(),
            peak_acceleration.component_div(max_acceleration).max(),
        )
    }

    #[test]
    fn per_axis_limits_bound_each_body_rate() {
        let (max_velocity, max_acceleration) = (Vector3::new(0.4, 1.0, 2.0), Vector3::new(0.3, 3.0, 1.0));
        let trapezoidal = SlerpSegment::trapezoidal(start(), goal(), max_velocity, max_acceleration).unwrap();
        let minimum_jerk =
            SlerpSegment::minimum_jerk_with_limits(start(), goal(), max_velocity, max_acceleration).unwrap();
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
            SlerpSegment::trapezoidal(start(), goal(), Vector3::repeat(1.0), Vector3::repeat(2.0)).unwrap(),
        );
        assert_eq!(sampler.update(&(), 0.01).unwrap(), OrientationSetpoint::hold(start()));
        let moving = sampler.update(&(), 0.5).unwrap();
        assert!(moving.angular_velocity.norm() > 0.0);
        assert_eq!(sampler.update(&(), 100.0).unwrap(), OrientationSetpoint::hold(goal()));
        assert!(sampler.is_complete());
    }

    #[test]
    fn works_in_f32() {
        let goal = UnitQuaternion::from_scaled_axis(Vector3::new(0.0_f32, 0.0, 1.0));
        let segment = SlerpSegment::minimum_jerk(UnitQuaternion::identity(), goal, 1.0).unwrap();
        assert!((segment.sample(0.5).unwrap().orientation.angle() - 0.5).abs() < 1e-6);
        assert_eq!(segment.sample(1.0).unwrap(), OrientationSetpoint::hold(goal));
        let scaling = Trapezoidal::new(1.0_f32, 1.0).unwrap();
        assert!(SlerpSegment::new(UnitQuaternion::identity(), goal, scaling).is_ok());
    }
}
