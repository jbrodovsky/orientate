//! Path following: paths, and the laws that steer a vehicle onto them and along them.
//!
//! A [`Path`] projects a position $p$ onto itself, giving the closest point $q$ with the path's
//! unit tangent $\hat{t}$ and signed curvature $\kappa$ there (a [`PathPoint`]). A
//! [`PathState`] adds the vehicle's ground velocity $v$ and the signed cross-track error
//!
//! ```math
//! e = (p - q) \cdot \hat{n}, \qquad \hat{n} = (-t_2, t_1),
//! ```
//!
//! where $\hat{n}$ is the tangent turned positively by a right angle (see [`Turn`]), so $e > 0$
//! on the side the path turns toward when $\kappa > 0$. Laws read only this local geometry,
//! never the path itself: a [`Line`], an [`Orbit`], or a curve of the caller's own that
//! implements [`Path`].
//!
//! Everything here is planar: [`Path::project`] takes a `Vector2`, [`PathState::new`] takes a
//! `VehicleState<T, 2>`, and a [`CourseSetpoint`] is a single angle, because a signed
//! cross-track error exists only in the plane. A vehicle with a third axis (altitude, depth)
//! projects its position and velocity onto the horizontal plane for the path law and commands
//! the remaining axis separately: along a [`Line`], interpolate that axis between the leg's
//! ends at [`Line::along_track_fraction`], or follow it with its own segment. A straight-line
//! following law in $N$ dimensions, with a cross-track vector rather than a signed scalar, is
//! deliberately not built (docs/design.md, decision 34).
//!
//! Every law returns a [`CourseSetpoint`]: a course $\chi_d$ to steer, and a course rate
//! $\dot{\chi}_d$ to feed forward. With the path course $\chi_p$, the path course rate
//! $\dot{\chi}_p$ and the cross-track rate $\dot{e}$ from the [`PathState`]:
//!
//! | Law | Course $\chi_d$ |
//! |---|---|
//! | [`LineOfSight`] | $\chi_p - \arctan(e / \Delta)$ |
//! | [`IntegralLineOfSight`] | $\chi_p - \arctan((e + \sigma e_i) / \Delta)$ |
//! | [`PurePursuit`] | toward the point a lookahead $L$ from the vehicle along the path |
//! | [`VectorField`] | $\chi_p - \chi_\infty \frac{2}{\pi} \arctan(k e)$ |
//!
//! [`CourseRateLimiter`] limits how fast any of them turns the command.
//!
//! A vehicle that can't stop holds by circling: a [`Loiter`] counts the time and the turns
//! about an [`Orbit`]'s center while a law follows the orbit, and reports when its
//! [`LoiterLimit`] is reached, so a [`Sequencer`](crate::Sequencer) hold can end on turns as well
//! as time.
//!
//! # Examples
//!
//! Steering back onto a line from 20 m to its side:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::vehicle::VehicleState;
//! use orientate::vehicle::path::{Line, LineOfSight, PathState};
//! use orientate::{Guidance, GuidanceError};
//!
//! let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(100.0, 0.0))?;
//! let mut law = LineOfSight::new(20.0)?;
//!
//! // 20 m off on the positive side of the line, so steer 45 degrees back across it.
//! let vehicle = VehicleState::new(Vector2::new(10.0, 20.0), Vector2::new(5.0, 0.0));
//! let setpoint = law.update(&PathState::new(&vehicle, &line)?, 0.1)?;
//! assert!((setpoint.course + core::f64::consts::FRAC_PI_4).abs() < 1e-12);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, Vector2};

use crate::reference::compensated_sum;
use crate::validate::{finite, finite_vector, positive};
use crate::vehicle::{Turn, VehicleState, wrap_angle};
use crate::{Guidance, GuidanceError};

/// A course command: the course to steer and the rate to feed forward.
///
/// The course $\chi_d$ is measured from the first axis toward the second (see the
/// [`vehicle`](crate::vehicle) module), wrapped to $(-\pi, \pi]$. The course rate
/// $\dot{\chi}_d$, in rad/s, is the turn rate of the motion the law intends: a course controller
/// feeds it forward, and a lateral-acceleration autopilot commands $a = U \dot{\chi}_d$ at
/// ground speed $U$. Plain data, like [`Setpoint`](crate::Setpoint): every law returns a finite
/// one, and [`CourseSetpoint::is_finite`] checks one built by hand.
///
/// # Examples
///
/// ```
/// use orientate::vehicle::path::CourseSetpoint;
///
/// let setpoint = CourseSetpoint::new(0.5, -0.1);
/// assert_eq!(setpoint.course_rate, -0.1);
/// assert!(setpoint.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct CourseSetpoint<T: RealField + Copy> {
    /// The course $\chi_d$, in radians.
    pub course: T,
    /// The course rate feedforward $\dot{\chi}_d$, in rad/s.
    pub course_rate: T,
}

impl<T: RealField + Copy> CourseSetpoint<T> {
    /// Creates a course setpoint from its two components.
    ///
    /// # Arguments
    ///
    /// * `course` - The course $\chi_d$, in radians.
    /// * `course_rate` - The course rate feedforward $\dot{\chi}_d$, in rad/s.
    ///
    /// # Returns
    ///
    /// The setpoint, unchecked and not wrapped.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::vehicle::path::CourseSetpoint;
    ///
    /// assert_eq!(CourseSetpoint::new(1.0_f32, 0.0).course, 1.0);
    /// ```
    pub const fn new(course: T, course_rate: T) -> Self {
        Self { course, course_rate }
    }

    /// Checks that both components are finite.
    ///
    /// # Returns
    ///
    /// `true` if neither the course nor the course rate is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::vehicle::path::CourseSetpoint;
    ///
    /// assert!(!CourseSetpoint::new(f64::NAN, 0.0).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.course.is_finite() && self.course_rate.is_finite()
    }
}

/// A point on a path, with the path's direction and curvature there.
///
/// The tangent $\hat{t}$ is a unit vector in the direction of travel. The curvature $\kappa$ is
/// signed: positive where the path turns positively (toward $\hat{n}$), negative where it turns
/// negatively, and zero where it is straight. The center of curvature is $q + \hat{n} / \kappa$.
///
/// # Invariant
///
/// Every component is finite and $\lVert \hat{t} \rVert = 1$ to rounding.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::PathPoint;
///
/// // Heading along the second axis on a positive turn of radius 50.
/// let point = PathPoint::new(Vector2::new(50.0, 0.0), Vector2::new(0.0, 2.0), 0.02)?;
/// assert_eq!(point.tangent(), &Vector2::new(0.0, 1.0));
/// assert_eq!(point.normal(), Vector2::new(-1.0, 0.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathPoint<T: RealField + Copy> {
    point: Vector2<T>,
    tangent: Vector2<T>,
    curvature: T,
}

impl<T: RealField + Copy> PathPoint<T> {
    /// Creates a path point, normalizing the tangent.
    ///
    /// # Arguments
    ///
    /// * `point` - The point $q$ on the path.
    /// * `tangent` - The direction of travel at $q$, of any nonzero length.
    /// * `curvature` - The signed curvature $\kappa$ at $q$, in 1/m (or 1 per the caller's unit).
    ///
    /// # Returns
    ///
    /// The path point, with the tangent scaled to unit length.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if the tangent is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PathPoint;
    ///
    /// assert_eq!(PathPoint::new(Vector2::zeros(), Vector2::zeros(), 0.0), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(point: Vector2<T>, tangent: Vector2<T>, curvature: T) -> Result<Self, GuidanceError> {
        finite_vector(&point)?;
        finite(curvature)?;
        Ok(Self {
            point,
            tangent: unit(&tangent)?,
            curvature,
        })
    }

    /// The point on the path.
    ///
    /// # Returns
    ///
    /// The point $q$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PathPoint;
    ///
    /// let point = PathPoint::new(Vector2::new(1.0, 2.0), Vector2::new(1.0, 0.0), 0.0)?;
    /// assert_eq!(point.point(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn point(&self) -> &Vector2<T> {
        &self.point
    }

    /// The unit tangent, the direction of travel.
    ///
    /// # Returns
    ///
    /// The tangent $\hat{t}$, of unit length.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PathPoint;
    ///
    /// let point = PathPoint::new(Vector2::zeros(), Vector2::new(3.0, 4.0), 0.0)?;
    /// assert!((point.tangent() - Vector2::new(0.6, 0.8)).norm() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn tangent(&self) -> &Vector2<T> {
        &self.tangent
    }

    /// The unit normal, the tangent turned positively by a right angle.
    ///
    /// ```math
    /// \hat{n} = (-t_2, t_1)
    /// ```
    ///
    /// # Returns
    ///
    /// The normal $\hat{n}$, of unit length.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PathPoint;
    ///
    /// let point = PathPoint::new(Vector2::zeros(), Vector2::new(1.0, 0.0), 0.0)?;
    /// assert_eq!(point.normal(), Vector2::new(0.0, 1.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn normal(&self) -> Vector2<T> {
        Vector2::new(-self.tangent.y, self.tangent.x)
    }

    /// The signed curvature.
    ///
    /// # Returns
    ///
    /// The curvature $\kappa$: positive on a positive turn, zero on a straight.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PathPoint;
    ///
    /// let point = PathPoint::new(Vector2::zeros(), Vector2::new(1.0, 0.0), -0.1)?;
    /// assert_eq!(point.curvature(), -0.1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn curvature(&self) -> T {
        self.curvature
    }
}

/// A planar path that a vehicle can follow.
///
/// The one thing a path does is project a position onto itself. Path-following laws read only
/// the result, so any curve works: implement [`Path::project`] for it.
///
/// # For implementors
///
/// - Return the closest point $q$ on the path, so that $p - q$ is normal to the tangent there.
///   Where several points are equally close, pick one deterministically.
/// - Return [`GuidanceError::NonFinite`] for a non-finite position, or if the projection
///   overflows.
///
/// # Examples
///
/// The first axis as a path, traveled in the positive direction:
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::{Path, PathPoint};
///
/// struct FirstAxis;
///
/// impl Path for FirstAxis {
///     type Scalar = f64;
///
///     fn project(&self, position: &Vector2<f64>) -> Result<PathPoint<f64>, GuidanceError> {
///         PathPoint::new(Vector2::new(position.x, 0.0), Vector2::new(1.0, 0.0), 0.0)
///     }
/// }
///
/// let point = FirstAxis.project(&Vector2::new(4.0, -3.0))?;
/// assert_eq!(point.point(), &Vector2::new(4.0, 0.0));
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait Path {
    /// The real scalar, `f32` or `f64`.
    type Scalar: RealField + Copy;

    /// Projects a position onto the path.
    ///
    /// # Arguments
    ///
    /// * `position` - The position $p$ to project.
    ///
    /// # Returns
    ///
    /// The closest point $q$ on the path, with the tangent and curvature there.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `position` contains a NaN or $\pm\infty$, or if the
    /// projection overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::{Line, Path};
    ///
    /// let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(0.0, 10.0))?;
    /// assert_eq!(line.project(&Vector2::new(3.0, 4.0))?.point(), &Vector2::new(0.0, 4.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn project(&self, position: &Vector2<Self::Scalar>) -> Result<PathPoint<Self::Scalar>, GuidanceError>;
}

/// What a path-following law reads: the vehicle and where it is relative to the path.
///
/// It holds the vehicle state, its closest point on the path and its cross-track error, and is
/// built from a [`VehicleState`] and a [`Path`] by [`PathState::new`], so the projection always
/// matches the position. Its rates are the time derivatives along the vehicle's ground velocity
/// $v$: the cross-track rate
///
/// ```math
/// \dot{e} = v \cdot \hat{n}
/// ```
///
/// and the path course rate, the turn rate of the tangent at the closest point as that point
/// slides along the path,
///
/// ```math
/// \dot{\chi}_p = \frac{\kappa \, (v \cdot \hat{t})}{1 - \kappa e}.
/// ```
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::path::{Line, PathState};
///
/// let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(10.0, 0.0))?;
/// let vehicle = VehicleState::new(Vector2::new(5.0, -2.0), Vector2::new(1.0, 0.5));
/// let state = PathState::new(&vehicle, &line)?;
/// assert_eq!(state.cross_track_error(), -2.0);
/// assert_eq!(state.cross_track_rate(), 0.5);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathState<T: RealField + Copy> {
    vehicle: VehicleState<T, 2>,
    point: PathPoint<T>,
    cross_track_error: T,
}

impl<T: RealField + Copy> PathState<T> {
    /// Projects a vehicle onto a path.
    ///
    /// # Arguments
    ///
    /// * `vehicle` - The vehicle's position $p$ and ground velocity $v$.
    /// * `path` - The path to follow.
    ///
    /// # Returns
    ///
    /// The state, with the closest point $q$ and the cross-track error
    /// $e = (p - q) \cdot \hat{n}$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the vehicle state contains a NaN or $\pm\infty$, or if
    /// the projection or the cross-track error overflows, and any error from
    /// [`Path::project`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::{Turn, VehicleState};
    /// use orientate::vehicle::path::{Orbit, PathState};
    ///
    /// // 10 m outside a positive orbit of radius 50, whose normal points to the center.
    /// let orbit = Orbit::new(Vector2::zeros(), 50.0, Turn::Positive)?;
    /// let vehicle = VehicleState::new(Vector2::new(60.0, 0.0), Vector2::zeros());
    /// assert_eq!(PathState::new(&vehicle, &orbit)?.cross_track_error(), -10.0);
    ///
    /// let lost = VehicleState::new(Vector2::new(f64::NAN, 0.0), Vector2::zeros());
    /// assert_eq!(PathState::new(&lost, &orbit), Err(GuidanceError::NonFinite));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new<P: Path<Scalar = T>>(vehicle: &VehicleState<T, 2>, path: &P) -> Result<Self, GuidanceError> {
        if !vehicle.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let point = path.project(&vehicle.position)?;
        let cross_track_error = finite((vehicle.position - point.point).dot(&point.normal()))?;
        Ok(Self {
            vehicle: *vehicle,
            point,
            cross_track_error,
        })
    }

    /// The vehicle's position and ground velocity.
    ///
    /// # Returns
    ///
    /// The vehicle state the path state was built from.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::path::{Line, PathState};
    ///
    /// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 1.0))?;
    /// let vehicle = VehicleState::new(Vector2::new(2.0, 0.0), Vector2::new(1.0, 0.0));
    /// assert_eq!(PathState::new(&vehicle, &line)?.vehicle(), &vehicle);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn vehicle(&self) -> &VehicleState<T, 2> {
        &self.vehicle
    }

    /// The closest point on the path, with its tangent and curvature.
    ///
    /// # Returns
    ///
    /// The path point $q$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::path::{Line, PathState};
    ///
    /// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
    /// let vehicle = VehicleState::new(Vector2::new(7.0, 3.0), Vector2::zeros());
    /// assert_eq!(PathState::new(&vehicle, &line)?.path_point().point(), &Vector2::new(7.0, 0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn path_point(&self) -> &PathPoint<T> {
        &self.point
    }

    /// The signed cross-track error.
    ///
    /// # Returns
    ///
    /// The cross-track error $e = (p - q) \cdot \hat{n}$, positive on the side of the
    /// normal $\hat{n}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::path::{Line, PathState};
    ///
    /// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
    /// let vehicle = VehicleState::new(Vector2::new(7.0, 3.0), Vector2::zeros());
    /// assert_eq!(PathState::new(&vehicle, &line)?.cross_track_error(), 3.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn cross_track_error(&self) -> T {
        self.cross_track_error
    }

    /// The course of the path at the closest point.
    ///
    /// ```math
    /// \chi_p = \operatorname{atan2}(t_2, t_1)
    /// ```
    ///
    /// # Returns
    ///
    /// The path course $\chi_p \in (-\pi, \pi]$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::path::{Line, PathState};
    ///
    /// let line = Line::new(Vector2::zeros(), Vector2::new(0.0, -1.0))?;
    /// let vehicle = VehicleState::new(Vector2::zeros(), Vector2::zeros());
    /// let path_course = PathState::new(&vehicle, &line)?.path_course();
    /// assert!((path_course + core::f64::consts::FRAC_PI_2).abs() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn path_course(&self) -> T {
        wrap_angle(self.point.tangent.y.atan2(self.point.tangent.x))
    }

    /// The rate of change of the cross-track error along the ground velocity.
    ///
    /// ```math
    /// \dot{e} = v \cdot \hat{n}
    /// ```
    ///
    /// # Returns
    ///
    /// The cross-track rate $\dot{e}$, which can overflow to $\pm\infty$ for an extreme
    /// velocity; the laws reject a setpoint built from it.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::path::{Line, PathState};
    ///
    /// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
    /// let vehicle = VehicleState::new(Vector2::new(0.0, 5.0), Vector2::new(3.0, -4.0));
    /// assert_eq!(PathState::new(&vehicle, &line)?.cross_track_rate(), -4.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn cross_track_rate(&self) -> T {
        self.vehicle.velocity.dot(&self.point.normal())
    }

    /// The turn rate of the path's tangent at the closest point.
    ///
    /// ```math
    /// \dot{\chi}_p = \frac{\kappa \, (v \cdot \hat{t})}{1 - \kappa e}
    /// ```
    ///
    /// The closest point moves along the path at $(v \cdot \hat{t}) / (1 - \kappa e)$. At the
    /// center of curvature, $1 - \kappa e = 0$, every point of a circle is equally close and the
    /// closest point has no speed; there, beyond it, and wherever the quotient overflows, the
    /// rate is zero.
    ///
    /// # Returns
    ///
    /// The path course rate $\dot{\chi}_p$, zero on a straight.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::{Turn, VehicleState};
    /// use orientate::vehicle::path::{Orbit, PathState};
    ///
    /// // On a positive orbit of radius 10 at 2 m/s: the tangent turns at 0.2 rad/s.
    /// let orbit = Orbit::new(Vector2::zeros(), 10.0_f64, Turn::Positive)?;
    /// let vehicle = VehicleState::new(Vector2::new(10.0, 0.0), Vector2::new(0.0, 2.0));
    /// assert!((PathState::new(&vehicle, &orbit)?.path_course_rate() - 0.2).abs() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn path_course_rate(&self) -> T {
        let curvature = self.point.curvature;
        let denominator = T::one() - curvature * self.cross_track_error;
        if curvature == T::zero() || denominator <= T::zero() {
            return T::zero();
        }
        let rate = curvature * self.vehicle.velocity.dot(&self.point.tangent) / denominator;
        if rate.is_finite() { rate } else { T::zero() }
    }
}

/// An infinite straight line, traveled from `start` toward `end`.
///
/// The line runs past both points: a law keeps following it beyond `end` until the layer above
/// (a [`Sequencer`](crate::Sequencer)) switches to the next leg. Its curvature is zero.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::{Line, Path};
///
/// let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(10.0, 10.0))?;
/// let point = line.project(&Vector2::new(10.0, 0.0))?;
/// assert!((point.point() - Vector2::new(5.0, 5.0)).norm() < 1e-12);
/// assert_eq!(point.curvature(), 0.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Line<T: RealField + Copy> {
    start: Vector2<T>,
    end: Vector2<T>,
    tangent: Vector2<T>,
}

impl<T: RealField + Copy> Line<T> {
    /// Creates the line through two points.
    ///
    /// # Arguments
    ///
    /// * `start` - A point on the line, the start of a leg.
    /// * `end` - A second point, which sets the direction of travel $\hat{t}$.
    ///
    /// # Returns
    ///
    /// The line.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either point contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::ZeroLength`] if the points coincide, since then the line has no direction:
    /// a leg whose ends coincide is already there, not a bad parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::Line;
    ///
    /// let point = Vector2::new(1.0, 1.0);
    /// assert_eq!(Line::new(point, point), Err(GuidanceError::ZeroLength));
    /// ```
    pub fn new(start: Vector2<T>, end: Vector2<T>) -> Result<Self, GuidanceError> {
        finite_vector(&start)?;
        finite_vector(&end)?;
        let direction = end - start;
        let direction = if direction.iter().all(ComplexField::is_finite) {
            direction
        } else {
            let two = T::one() + T::one();
            end.unscale(two) - start.unscale(two)
        };
        if direction == Vector2::zeros() {
            return Err(GuidanceError::ZeroLength);
        }
        Ok(Self {
            start,
            end,
            tangent: unit(&direction)?,
        })
    }

    /// The point the line was built from as its start.
    ///
    /// # Returns
    ///
    /// The start point.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::Line;
    ///
    /// let line = Line::new(Vector2::new(1.0, 2.0), Vector2::new(3.0, 2.0))?;
    /// assert_eq!(line.start(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn start(&self) -> &Vector2<T> {
        &self.start
    }

    /// The point the line was built from as its end.
    ///
    /// # Returns
    ///
    /// The end point.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::Line;
    ///
    /// let line = Line::new(Vector2::new(1.0, 2.0), Vector2::new(3.0, 2.0))?;
    /// assert_eq!(line.end(), &Vector2::new(3.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn end(&self) -> &Vector2<T> {
        &self.end
    }

    /// The direction of travel.
    ///
    /// # Returns
    ///
    /// The unit tangent $\hat{t}$, from `start` toward `end`.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::Line;
    ///
    /// let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(0.0, -5.0))?;
    /// assert_eq!(line.tangent(), &Vector2::new(0.0, -1.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn tangent(&self) -> &Vector2<T> {
        &self.tangent
    }

    /// The fraction of the leg covered at a position, along the direction of travel.
    ///
    /// ```math
    /// s = \frac{(p - p_s) \cdot \hat{t}}{\lVert p_e - p_s \rVert}
    /// ```
    ///
    /// Zero at `start`, one at `end`, negative behind `start` and past one beyond `end`: the
    /// projection is onto the infinite line, not clamped to the leg. This is the hook for a
    /// vehicle with a third axis (see the [module docs](self)): follow the line in the plane,
    /// and interpolate the remaining axis between the leg's ends at this fraction,
    /// $a_s + s \left( a_e - a_s \right)$.
    ///
    /// # Arguments
    ///
    /// * `position` - The position $p$ to measure along the line.
    ///
    /// # Returns
    ///
    /// The fraction $s$ of the leg from `start` to `end` covered by projecting $p$ onto the
    /// line.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `position` contains a NaN or $\pm\infty$, or if the
    /// fraction overflows.
    ///
    /// # Examples
    ///
    /// A 3-D leg whose horizontal part runs along the first axis from 0 to 10, climbing from
    /// 0 to 100 on the third axis: halfway along the plane, climb halfway too.
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::Line;
    ///
    /// let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(10.0, 0.0))?;
    /// let fraction = line.along_track_fraction(&Vector2::new(5.0, 40.0))?;
    /// assert_eq!(fraction, 0.5);
    /// assert_eq!(0.0 + fraction * (100.0 - 0.0), 50.0);
    /// assert_eq!(line.along_track_fraction(&Vector2::new(15.0, 0.0))?, 1.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn along_track_fraction(&self, position: &Vector2<T>) -> Result<T, GuidanceError> {
        finite_vector(position)?;
        // Each difference is halved if it would overflow, carrying the factor along, so the
        // fraction is a ratio of two finite scaled quantities even when the leg (or the offset)
        // spans the whole float range.
        let two = T::one() + T::one();
        let (displacement, displacement_factor) = {
            let difference = self.end - self.start;
            if difference.iter().all(ComplexField::is_finite) {
                (difference, T::one())
            } else {
                (self.end.unscale(two) - self.start.unscale(two), two)
            }
        };
        let (offset, offset_factor) = {
            let difference = position - self.start;
            if difference.iter().all(ComplexField::is_finite) {
                (difference, T::one())
            } else {
                (position.unscale(two) - self.start.unscale(two), two)
            }
        };
        // By the largest component first, so the length cannot overflow.
        let scale = displacement.amax();
        let length = displacement.unscale(scale).norm() * scale;
        finite(length)?;
        finite(offset.dot(&self.tangent) / length * offset_factor / displacement_factor)
    }
}

impl<T: RealField + Copy> Path for Line<T> {
    type Scalar = T;

    /// Projects a position onto the line.
    ///
    /// ```math
    /// q = p_s + \hat{t} \left( (p - p_s) \cdot \hat{t} \right)
    /// ```
    fn project(&self, position: &Vector2<T>) -> Result<PathPoint<T>, GuidanceError> {
        finite_vector(position)?;
        let along = (position - self.start).dot(&self.tangent);
        let point = self.start + self.tangent * along;
        finite_vector(&point)?;
        Ok(PathPoint {
            point,
            tangent: self.tangent,
            curvature: T::zero(),
        })
    }
}

/// A circle about a center, traveled in a given direction.
///
/// A positive orbit turns positively, with curvature $\kappa = 1 / \rho$ and the normal
/// $\hat{n}$ pointing to the center, so the cross-track error is $e = \rho - d$ at a distance
/// $d$ from the center. A negative orbit has $\kappa = -1 / \rho$, its normal points away from
/// the center, and $e = d - \rho$.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::Turn;
/// use orientate::vehicle::path::{Orbit, Path};
///
/// let orbit = Orbit::new(Vector2::new(100.0, 0.0), 50.0, Turn::Negative)?;
/// let point = orbit.project(&Vector2::new(100.0, 80.0))?;
/// assert_eq!(point.point(), &Vector2::new(100.0, 50.0));
/// // At the top of a negative orbit, travel is along the first axis.
/// assert_eq!(point.tangent(), &Vector2::new(1.0, 0.0));
/// assert_eq!(point.curvature(), -0.02);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Orbit<T: RealField + Copy> {
    center: Vector2<T>,
    radius: T,
    turn: Turn,
}

impl<T: RealField + Copy> Orbit<T> {
    /// Creates an orbit.
    ///
    /// # Arguments
    ///
    /// * `center` - The center $c$.
    /// * `radius` - The radius $\rho > 0$.
    /// * `turn` - The direction of travel around the center.
    ///
    /// # Returns
    ///
    /// The orbit.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the center or the radius contains a NaN or $\pm\infty$,
    /// and [`GuidanceError::InvalidParameter`] if the radius is not $> 0$, or so small that its
    /// curvature $1 / \rho$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::Orbit;
    ///
    /// assert_eq!(Orbit::new(Vector2::zeros(), 0.0, Turn::Positive), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(Orbit::new(Vector2::zeros(), 1e-320, Turn::Positive), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(center: Vector2<T>, radius: T, turn: Turn) -> Result<Self, GuidanceError> {
        finite_vector(&center)?;
        let radius = positive(radius)?;
        if !radius.recip().is_finite() {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self { center, radius, turn })
    }

    /// The center of the orbit.
    ///
    /// # Returns
    ///
    /// The center $c$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::Orbit;
    ///
    /// assert_eq!(Orbit::new(Vector2::new(1.0, 2.0), 5.0, Turn::Positive)?.center(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn center(&self) -> &Vector2<T> {
        &self.center
    }

    /// The radius of the orbit.
    ///
    /// # Returns
    ///
    /// The radius $\rho$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::Orbit;
    ///
    /// assert_eq!(Orbit::new(Vector2::zeros(), 5.0, Turn::Positive)?.radius(), 5.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn radius(&self) -> T {
        self.radius
    }

    /// The direction of travel.
    ///
    /// # Returns
    ///
    /// The turn the orbit was built with.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::Orbit;
    ///
    /// assert_eq!(Orbit::new(Vector2::zeros(), 5.0, Turn::Negative)?.turn(), Turn::Negative);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn turn(&self) -> Turn {
        self.turn
    }
}

impl<T: RealField + Copy> Path for Orbit<T> {
    type Scalar = T;

    /// Projects a position radially onto the circle.
    ///
    /// ```math
    /// q = c + \rho \hat{r}, \qquad \hat{r} = \frac{p - c}{\lVert p - c \rVert}, \qquad
    /// \hat{t} = \lambda (-r_2, r_1), \qquad \kappa = \frac{\lambda}{\rho}
    /// ```
    ///
    /// At the center every point is equally close; the projection then takes
    /// $\hat{r} = (1, 0)$.
    fn project(&self, position: &Vector2<T>) -> Result<PathPoint<T>, GuidanceError> {
        finite_vector(position)?;
        let offset = position - self.center;
        finite_vector(&offset)?;
        let radial = if offset == Vector2::zeros() {
            Vector2::x()
        } else {
            unit(&offset)?
        };
        let sign = self.turn.sign::<T>();
        let point = self.center + radial * self.radius;
        finite_vector(&point)?;
        Ok(PathPoint {
            point,
            tangent: Vector2::new(-radial.y, radial.x) * sign,
            curvature: sign / self.radius,
        })
    }
}

/// Lookahead-based line-of-sight (LOS) guidance.
///
/// Steers toward a point a lookahead distance $\Delta$ ahead of the closest point on the path:
///
/// ```math
/// \chi_d = \chi_p - \arctan\!\left( \frac{e}{\Delta} \right), \qquad
/// \dot{\chi}_d = \dot{\chi}_p - \frac{\Delta \, \dot{e}}{e^2 + \Delta^2}
/// ```
///
/// A vehicle that holds $\chi_d$ at ground speed $U$ closes on a straight line as
/// $\dot{e} = -U e / \sqrt{e^2 + \Delta^2}$: at full speed from far away, then exponentially with
/// time constant $\Delta / U$. A shorter lookahead converges faster but turns harder; the command
/// turns at most $0.385 U / \Delta$ while converging on a line. Under a crosswind or current
/// a vehicle that steers its heading rather than its course settles off the path; use
/// [`IntegralLineOfSight`] then. Stateless: `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::path::{Line, LineOfSight, PathState};
/// use orientate::{Guidance, GuidanceError};
///
/// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
/// let mut law = LineOfSight::new(10.0)?;
/// // On the line and moving along it: steer along it, with no turn.
/// let vehicle = VehicleState::new(Vector2::new(5.0, 0.0), Vector2::new(2.0, 0.0));
/// let setpoint = law.update(&PathState::new(&vehicle, &line)?, 0.1)?;
/// assert_eq!((setpoint.course, setpoint.course_rate), (0.0, 0.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineOfSight<T: RealField + Copy> {
    lookahead: T,
}

impl<T: RealField + Copy> LineOfSight<T> {
    /// Creates a LOS law.
    ///
    /// # Arguments
    ///
    /// * `lookahead` - The lookahead distance $\Delta > 0$, in the units of the position.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `lookahead` is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    ///
    /// assert_eq!(LineOfSight::new(0.0), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(LineOfSight::new(f64::INFINITY), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(lookahead: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            lookahead: positive(lookahead)?,
        })
    }

    /// The lookahead distance.
    ///
    /// # Returns
    ///
    /// The lookahead $\Delta$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    ///
    /// assert_eq!(LineOfSight::new(25.0)?.lookahead(), 25.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn lookahead(&self) -> T {
        self.lookahead
    }
}

impl<T: RealField + Copy> Guidance for LineOfSight<T> {
    type Scalar = T;
    type State = PathState<T>;
    type Setpoint = CourseSetpoint<T>;

    fn update(&mut self, state: &PathState<T>, time_step: T) -> Result<CourseSetpoint<T>, GuidanceError> {
        positive(time_step)?;
        let cross_track_error = state.cross_track_error();
        let ratio = cross_track_error / self.lookahead;
        let course = state.path_course() - ratio.atan();
        let course_rate =
            state.path_course_rate() - damped_quotient(state.cross_track_rate(), cross_track_error, self.lookahead);
        checked_setpoint(course, course_rate)
    }

    fn reset(&mut self) {}
}

/// Integral line-of-sight (ILOS) guidance, which cancels a steady crosswind or current.
///
/// A vehicle that steers its heading through a crosswind or current crabs: its course differs
/// from its heading by a drift angle $\beta$, and plain LOS settles where
/// $\arctan(e / \Delta) = -\beta$, off the path. ILOS adds an integral of the cross-track error
/// $e_i$, with gain $\sigma > 0$, that grows until it supplies the drift angle itself
/// (Børhaug, Pavlov and Pettersen, 2008):
///
/// ```math
/// \chi_d = \chi_p - \arctan\!\left( \frac{e + \sigma e_i}{\Delta} \right), \qquad
/// \dot{e}_i = \frac{\Delta \, e}{(e + \sigma e_i)^2 + \Delta^2}
/// ```
///
/// The integral moves only while $e \neq 0$, so it rests where the vehicle is on the path, and
/// its rate falls as $(e + \sigma e_i)$ grows, which keeps it from winding up. Each update
/// returns the command for the current integral and then steps the integral forward by
/// $\dot{e}_i \Delta t$. The feedforward is
///
/// ```math
/// \dot{\chi}_d = \dot{\chi}_p - \frac{\Delta \left( \dot{e} + \sigma \dot{e}_i \right)}{(e + \sigma e_i)^2 + \Delta^2}.
/// ```
///
/// The integral belongs to one path: call [`Guidance::reset`] when the path changes.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::path::{IntegralLineOfSight, Line, PathState};
/// use orientate::{Guidance, GuidanceError};
///
/// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
/// let mut law = IntegralLineOfSight::new(10.0, 0.5)?;
/// // Held 1 m off the line, the integral grows and turns the command further back.
/// let vehicle = VehicleState::new(Vector2::new(0.0, 1.0), Vector2::new(2.0, 0.0));
/// let state = PathState::new(&vehicle, &line)?;
/// let first = law.update(&state, 0.1)?;
/// let later = law.update(&state, 0.1)?;
/// assert!(later.course < first.course);
/// assert!(law.cross_track_integral() > 0.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegralLineOfSight<T: RealField + Copy> {
    lookahead: T,
    integral_gain: T,
    cross_track_integral: T,
}

impl<T: RealField + Copy> IntegralLineOfSight<T> {
    /// Creates an ILOS law with a zero integral.
    ///
    /// # Arguments
    ///
    /// * `lookahead` - The lookahead distance $\Delta > 0$, in the units of the position.
    /// * `integral_gain` - The integral gain $\sigma > 0$, a speed (m/s, or the caller's distance
    ///   per second): the integral $e_i$ counts in seconds, so $\sigma e_i$ is a distance.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either parameter is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if either is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::IntegralLineOfSight;
    ///
    /// assert_eq!(IntegralLineOfSight::new(10.0, -0.5), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(lookahead: T, integral_gain: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            lookahead: positive(lookahead)?,
            integral_gain: positive(integral_gain)?,
            cross_track_integral: T::zero(),
        })
    }

    /// The lookahead distance.
    ///
    /// # Returns
    ///
    /// The lookahead $\Delta$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::IntegralLineOfSight;
    ///
    /// assert_eq!(IntegralLineOfSight::new(10.0, 0.5)?.lookahead(), 10.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn lookahead(&self) -> T {
        self.lookahead
    }

    /// The integral gain.
    ///
    /// # Returns
    ///
    /// The gain $\sigma$, a speed.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::IntegralLineOfSight;
    ///
    /// assert_eq!(IntegralLineOfSight::new(10.0, 0.5)?.integral_gain(), 0.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn integral_gain(&self) -> T {
        self.integral_gain
    }

    /// The integral of the cross-track error.
    ///
    /// # Returns
    ///
    /// The integral state $e_i$, in seconds: zero after [`IntegralLineOfSight::new`] and
    /// [`Guidance::reset`].
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::IntegralLineOfSight;
    ///
    /// assert_eq!(IntegralLineOfSight::new(10.0, 0.5)?.cross_track_integral(), 0.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn cross_track_integral(&self) -> T {
        self.cross_track_integral
    }
}

impl<T: RealField + Copy> Guidance for IntegralLineOfSight<T> {
    type Scalar = T;
    type State = PathState<T>;
    type Setpoint = CourseSetpoint<T>;

    fn update(&mut self, state: &PathState<T>, time_step: T) -> Result<CourseSetpoint<T>, GuidanceError> {
        let time_step = positive(time_step)?;
        let cross_track_error = state.cross_track_error();
        let offset = cross_track_error + self.integral_gain * self.cross_track_integral;
        let ratio = offset / self.lookahead;
        let course = state.path_course() - ratio.atan();
        let integral_rate = damped_quotient(cross_track_error, offset, self.lookahead);
        let feedback_rate = damped_quotient(
            state.cross_track_rate() + self.integral_gain * integral_rate,
            offset,
            self.lookahead,
        );
        let course_rate = state.path_course_rate() - feedback_rate;
        let setpoint = checked_setpoint(course, course_rate)?;
        self.cross_track_integral = finite(self.cross_track_integral + integral_rate * time_step)?;
        Ok(setpoint)
    }

    fn reset(&mut self) {
        self.cross_track_integral = T::zero();
    }
}

/// Pure pursuit: steer for a point on the path a lookahead distance $L$ from the vehicle.
///
/// The goal point $g$ lies a path length
///
/// ```math
/// s = \sqrt{L^2 - e^2}
/// ```
///
/// ahead of the closest point, or at the closest point itself when $|e| \ge L$. It is placed on
/// the circle of the path's local curvature, so on a [`Line`] or an [`Orbit`] it is exactly on
/// the path, and on a line exactly $L$ from the vehicle. On a circle it is at most half a turn
/// ahead, $|\kappa| s \le \pi$, since no point of a circle is farther than its far side.
///
/// The law flies the arc through the goal point tangent to the ground velocity (Coulter, 1992;
/// the $L_1$ law of Park, Deyst and How, 2004). That arc starts along the vehicle's course
/// $\chi$, so the setpoint is the course the vehicle already has and the arc's turn rate:
///
/// ```math
/// \chi_d = \chi, \qquad
/// \dot{\chi}_d = \frac{2 \, U \sin\eta}{\min(\lVert g - p \rVert, L)}
/// ```
///
/// where $\eta$ is the angle from the ground velocity to the line of sight $g - p$. The goal
/// point is at most $L$ away unless the path itself is farther, $|e| > L$; then the law steers
/// for the point $L$ away toward it, as implementations of the $L_1$ law do, so the turn back
/// toward a distant path doesn't weaken with the distance. A course
/// controller then turns at exactly $\dot{\chi}_d$, and a lateral-acceleration autopilot
/// commands $a = U \dot{\chi}_d = 2 U^2 \sin\eta / \lVert g - p \rVert$: both fly the arc, with
/// no course error to correct. On an orbit the arc is the orbit itself, at $U / \rho$. A goal
/// point behind the vehicle, $|\eta| > \pi / 2$, would give a wide arc, and none at all
/// directly behind, where $\sin\eta = 0$, so there $\eta$ is clamped to $\pm \pi / 2$, as
/// implementations of the $L_1$ law do: the vehicle turns back at $2 U / \lVert g - p \rVert$,
/// and from directly behind it turns toward the path's direction of travel $\hat{t}$ (positively
/// if that is ambiguous too). A vehicle that is not moving has no arc, so it is pointed at the
/// goal point with no rate. On a
/// line the goal point lies at $\chi_p - \arcsin(e / L)$ from the vehicle, a right angle at
/// $|e| = L$, so choose $L$ above the expected offsets. Stateless: `time_step` is checked, not
/// used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::path::{Line, PathState, PurePursuit};
/// use orientate::{Guidance, GuidanceError};
///
/// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
/// let mut law = PurePursuit::new(20.0_f64)?;
/// // 10 m off a line with a 20 m lookahead, moving along it at 5 m/s: the goal point is 30
/// // degrees off the course, so turn back toward the line at 2 U sin(eta) / L.
/// let vehicle = VehicleState::new(Vector2::new(0.0, 10.0), Vector2::new(5.0, 0.0));
/// let setpoint = law.update(&PathState::new(&vehicle, &line)?, 0.1)?;
/// assert_eq!(setpoint.course, 0.0);
/// assert!((setpoint.course_rate + 0.25).abs() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PurePursuit<T: RealField + Copy> {
    lookahead: T,
}

impl<T: RealField + Copy> PurePursuit<T> {
    /// Creates a pure pursuit law.
    ///
    /// # Arguments
    ///
    /// * `lookahead` - The lookahead distance $L > 0$, in the units of the position.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `lookahead` is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PurePursuit;
    ///
    /// assert_eq!(PurePursuit::new(-1.0), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(lookahead: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            lookahead: positive(lookahead)?,
        })
    }

    /// The lookahead distance.
    ///
    /// # Returns
    ///
    /// The lookahead $L$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::PurePursuit;
    ///
    /// assert_eq!(PurePursuit::new(30.0)?.lookahead(), 30.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn lookahead(&self) -> T {
        self.lookahead
    }

    /// The point the law steers for.
    ///
    /// The path length to it is $s = L \sqrt{(1 - r)(1 + r)}$ with $r = |e| / L$, zero for
    /// $r \ge 1$ and at most $\pi / |\kappa|$, and it lies on the circle of curvature $\kappa$
    /// through the closest point:
    ///
    /// ```math
    /// g = q + s \operatorname{sinc}(\kappa s) \, \hat{t}
    ///   + s \sin\!\left( \tfrac{\kappa s}{2} \right) \operatorname{sinc}\!\left( \tfrac{\kappa s}{2} \right) \hat{n}
    /// ```
    ///
    /// which is $q + s \hat{t}$ on a straight.
    ///
    /// # Arguments
    ///
    /// * `state` - The vehicle on its path.
    ///
    /// # Returns
    ///
    /// The goal point $g$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the goal point overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::path::{Line, PathState, PurePursuit};
    ///
    /// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
    /// let vehicle = VehicleState::new(Vector2::new(0.0, 6.0), Vector2::zeros());
    /// let goal = PurePursuit::new(10.0)?.goal_point(&PathState::new(&vehicle, &line)?)?;
    /// assert!((goal - Vector2::new(8.0, 0.0)).norm() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn goal_point(&self, state: &PathState<T>) -> Result<Vector2<T>, GuidanceError> {
        let point = state.path_point();
        let ratio = state.cross_track_error().abs() / self.lookahead;
        let along = if ratio < T::one() {
            self.lookahead * ((T::one() - ratio) * (T::one() + ratio)).sqrt()
        } else {
            T::zero()
        };
        let curvature = point.curvature();
        let along = if (curvature * along).abs() > T::pi() {
            T::pi() / curvature.abs()
        } else {
            along
        };
        let half = T::one() / (T::one() + T::one());
        let turned = curvature * along;
        let half_turned = turned * half;
        let goal = point.point()
            + point.tangent() * (along * sinc(turned))
            + point.normal() * (along * half_turned.sin() * sinc(half_turned));
        finite_vector(&goal)?;
        Ok(goal)
    }
}

impl<T: RealField + Copy> Guidance for PurePursuit<T> {
    type Scalar = T;
    type State = PathState<T>;
    type Setpoint = CourseSetpoint<T>;

    fn update(&mut self, state: &PathState<T>, time_step: T) -> Result<CourseSetpoint<T>, GuidanceError> {
        positive(time_step)?;
        let line_of_sight = self.goal_point(state)? - state.vehicle().position;
        finite_vector(&line_of_sight)?;
        if line_of_sight == Vector2::zeros() {
            // At the goal point, which rounding allows when the lookahead is tiny beside the
            // position: no line of sight, so steer along the path.
            return checked_setpoint(state.path_course(), state.path_course_rate());
        }
        let scale = line_of_sight.amax();
        let scaled = line_of_sight.unscale(scale);
        let scaled_distance = scaled.norm();
        let direction = scaled.unscale(scaled_distance);
        let Some(course) = state.vehicle().course() else {
            return checked_setpoint(direction.y.atan2(direction.x), T::zero());
        };
        let velocity = state.vehicle().velocity;
        let speed_times_sine = velocity.x * direction.y - velocity.y * direction.x;
        let speed_times_sine = if velocity.dot(&direction) >= T::zero() {
            speed_times_sine
        } else {
            // Behind the vehicle: eta clamped to plus or minus pi / 2.
            let side = if speed_times_sine == T::zero() {
                let tangent = state.path_point().tangent();
                let toward_tangent = velocity.x * tangent.y - velocity.y * tangent.x;
                if toward_tangent < T::zero() {
                    -T::one()
                } else {
                    T::one()
                }
            } else if speed_times_sine > T::zero() {
                T::one()
            } else {
                -T::one()
            };
            // hypot: the squared components of a fast vehicle would overflow.
            side * velocity.x.hypot(velocity.y)
        };
        // min(|g - p|, L), compared without forming |g - p|, which could overflow.
        let course_rate = if scaled_distance > self.lookahead / scale {
            (speed_times_sine + speed_times_sine) / self.lookahead
        } else {
            (speed_times_sine + speed_times_sine) / scaled_distance / scale
        };
        checked_setpoint(course, course_rate)
    }

    fn reset(&mut self) {}
}

/// Vector field guidance: a field of courses that converges onto the path.
///
/// Far from the path the field crosses it at the approach angle $\chi_\infty$, and near it the
/// field turns smoothly onto it, with the gain $k$ setting how sharply (Nelson, Barber, McLain
/// and Beard, 2007):
///
/// ```math
/// \chi_d = \chi_p - \chi_\infty \frac{2}{\pi} \arctan(k e), \qquad
/// \dot{\chi}_d = \dot{\chi}_p - \chi_\infty \frac{2}{\pi} \frac{k \, \dot{e}}{1 + (k e)^2}
/// ```
///
/// On a [`Line`] this is the straight-line field. On an [`Orbit`] of radius $\rho$, with
/// $\chi_\infty = \pi / 2$ and $k$ in place of the paper's $k / \rho$, it is the orbit field
/// $\chi_d = \gamma + \lambda \left( \frac{\pi}{2} + \arctan\left(k (d - \rho)\right) \right)$
/// for a vehicle at bearing $\gamma$ and distance $d$ from the center. With
/// $\chi_\infty = \pi / 2$ the field equals [`LineOfSight`] with $\Delta = 1 / k$. Stateless:
/// `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::path::{Line, PathState, VectorField};
/// use orientate::{Guidance, GuidanceError};
///
/// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
/// let approach_angle = core::f64::consts::FRAC_PI_3;
/// let mut law = VectorField::new(approach_angle, 0.05)?;
/// // Far from the line, cross it at nearly the approach angle.
/// let vehicle = VehicleState::new(Vector2::new(0.0, 1e5), Vector2::new(10.0, 0.0));
/// let setpoint = law.update(&PathState::new(&vehicle, &line)?, 0.1)?;
/// assert!((setpoint.course + approach_angle).abs() < 1e-3);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorField<T: RealField + Copy> {
    approach_angle: T,
    gain: T,
}

impl<T: RealField + Copy> VectorField<T> {
    /// Creates a vector field law.
    ///
    /// # Arguments
    ///
    /// * `approach_angle` - The angle $\chi_\infty \in (0, \pi / 2]$, in radians, at which the
    ///   field crosses the path far from it.
    /// * `gain` - The gain $k > 0$, in 1/m (or 1 per the caller's unit): how sharply the field
    ///   turns onto the path.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either parameter is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if the approach angle is outside $(0, \pi / 2]$ or the
    /// gain is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::VectorField;
    ///
    /// assert!(VectorField::new(core::f64::consts::FRAC_PI_2, 0.1).is_ok());
    /// assert_eq!(VectorField::new(2.0, 0.1), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(approach_angle: T, gain: T) -> Result<Self, GuidanceError> {
        let approach_angle = positive(approach_angle)?;
        if approach_angle > T::frac_pi_2() {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            approach_angle,
            gain: positive(gain)?,
        })
    }

    /// The approach angle.
    ///
    /// # Returns
    ///
    /// The approach angle $\chi_\infty$, in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::VectorField;
    ///
    /// assert_eq!(VectorField::new(1.0, 0.1)?.approach_angle(), 1.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn approach_angle(&self) -> T {
        self.approach_angle
    }

    /// The gain.
    ///
    /// # Returns
    ///
    /// The gain $k$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::VectorField;
    ///
    /// assert_eq!(VectorField::new(1.0, 0.1)?.gain(), 0.1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn gain(&self) -> T {
        self.gain
    }
}

impl<T: RealField + Copy> Guidance for VectorField<T> {
    type Scalar = T;
    type State = PathState<T>;
    type Setpoint = CourseSetpoint<T>;

    fn update(&mut self, state: &PathState<T>, time_step: T) -> Result<CourseSetpoint<T>, GuidanceError> {
        positive(time_step)?;
        let cross_track_error = state.cross_track_error();
        let cross_track_rate = state.cross_track_rate();
        let scaled_error = self.gain * cross_track_error;
        let amplitude = self.approach_angle / T::frac_pi_2();
        let course = state.path_course() - amplitude * scaled_error.atan();
        // Evaluate k * e_dot / (1 + (k * e)^2) without squaring large k * e. When k * e overflows,
        // 1 + (k * e)^2 = (k * e)^2 in floating point, so divide by max(k, |e|) first in
        // e_dot / (k * e^2).
        let feedback_rate = if !scaled_error.is_finite() {
            let rate_over_gain_error_sq = if self.gain >= cross_track_error.abs() {
                ((cross_track_rate / self.gain) / cross_track_error) / cross_track_error
            } else {
                ((cross_track_rate / cross_track_error) / self.gain) / cross_track_error
            };
            amplitude * rate_over_gain_error_sq
        } else if scaled_error.abs() <= T::one() {
            let damping = T::one() + scaled_error * scaled_error;
            amplitude * (self.gain * (cross_track_rate / damping))
        } else {
            let inverse_scaled = scaled_error.recip();
            let damping = T::one() + inverse_scaled * inverse_scaled;
            let quotient = cross_track_rate / cross_track_error;
            let scaled = if quotient.is_finite() {
                quotient * inverse_scaled
            } else {
                (cross_track_rate * inverse_scaled) / cross_track_error
            };
            amplitude * (scaled / damping)
        };
        let course_rate = state.path_course_rate() - feedback_rate;
        checked_setpoint(course, course_rate)
    }

    fn reset(&mut self) {}
}

/// Limits how fast a course command turns.
///
/// A filter on any [`CourseSetpoint`], as a [`Guidance`] law whose state is the raw command. It
/// keeps the last course it returned, $\chi_{k-1}$, and moves toward the raw course by at most
/// $\dot{\chi}_{\max} \Delta t$ a step, the short way round:
///
/// ```math
/// \delta = \operatorname{wrap}\left( \chi_{\text{raw}} - \chi_{k-1} \right), \qquad
/// \chi_k = \operatorname{wrap}\left( \chi_{k-1}
///   + \operatorname{sat}_{\dot{\chi}_{\max} \Delta t}(\delta) \right)
/// ```
///
/// Within the limit it returns the raw course (to rounding), with the raw rate clamped to
/// $\pm\dot{\chi}_{\max}$; at the limit its rate is $\pm\dot{\chi}_{\max}$. The first update
/// after [`CourseRateLimiter::new`] or [`Guidance::reset`] has no previous course, so it
/// returns the raw course. Keeping the limit outside the laws means a law's own state (the
/// [`IntegralLineOfSight`] integral) can be reset when the path changes while the limiter still
/// smooths the jump in course.
///
/// # Examples
///
/// ```
/// use orientate::vehicle::path::{CourseRateLimiter, CourseSetpoint};
/// use orientate::{Guidance, GuidanceError};
///
/// let mut limiter = CourseRateLimiter::new(0.5)?;
/// limiter.update(&CourseSetpoint::new(0.0, 0.0), 0.1)?;
/// // A quarter turn asked for at once: 0.05 rad this step, turning at the limit.
/// let limited = limiter.update(&CourseSetpoint::new(core::f64::consts::FRAC_PI_2, 0.0), 0.1)?;
/// assert!((limited.course - 0.05).abs() < 1e-15);
/// assert_eq!(limited.course_rate, 0.5);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CourseRateLimiter<T: RealField + Copy> {
    max_course_rate: T,
    /// The course returned by the last update, `None` before the first.
    last_course: Option<T>,
}

impl<T: RealField + Copy> CourseRateLimiter<T> {
    /// Creates a limiter with no previous course.
    ///
    /// # Arguments
    ///
    /// * `max_course_rate` - The limit $\dot{\chi}_{\max} > 0$, in rad/s.
    ///
    /// # Returns
    ///
    /// The limiter.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `max_course_rate` is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::CourseRateLimiter;
    ///
    /// assert_eq!(CourseRateLimiter::new(0.0), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(max_course_rate: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            max_course_rate: positive(max_course_rate)?,
            last_course: None,
        })
    }

    /// The course rate limit.
    ///
    /// # Returns
    ///
    /// The limit $\dot{\chi}_{\max}$, in rad/s.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::CourseRateLimiter;
    ///
    /// assert_eq!(CourseRateLimiter::new(0.3)?.max_course_rate(), 0.3);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_course_rate(&self) -> T {
        self.max_course_rate
    }
}

impl<T: RealField + Copy> Guidance for CourseRateLimiter<T> {
    type Scalar = T;
    type State = CourseSetpoint<T>;
    type Setpoint = CourseSetpoint<T>;

    fn update(&mut self, raw: &CourseSetpoint<T>, time_step: T) -> Result<CourseSetpoint<T>, GuidanceError> {
        let time_step = positive(time_step)?;
        if !raw.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let limit = self.max_course_rate;
        let clamped_rate = raw.course_rate.clamp(-limit, limit);
        // Each course is built from the last one and a step of at most the limit, never from
        // the raw course directly, so the limit holds by construction even for a raw course too
        // large for its turn to be resolved.
        let setpoint = self.last_course.map_or_else(
            || CourseSetpoint::new(wrap_angle(raw.course), clamped_rate),
            |last_course| {
                // Wrap first: subtracting from a huge course would lose `last_course` to rounding.
                let difference = wrap_angle(wrap_angle(raw.course) - last_course);
                let max_step = limit * time_step;
                if difference.abs() <= max_step {
                    CourseSetpoint::new(wrap_angle(last_course + difference), clamped_rate)
                } else {
                    let direction = if difference > T::zero() { T::one() } else { -T::one() };
                    CourseSetpoint::new(wrap_angle(last_course + direction * max_step), direction * limit)
                }
            },
        );
        self.last_course = Some(setpoint.course);
        Ok(setpoint)
    }

    fn reset(&mut self) {
        self.last_course = None;
    }
}

/// When a [`Loiter`] is complete: after a time, or after a number of turns.
///
/// Both count from the first update after [`Loiter::new`] or [`Guidance::reset`].
///
/// # Examples
///
/// ```
/// use orientate::vehicle::path::LoiterLimit;
///
/// let three_turns = LoiterLimit::Turns(3.0);
/// assert_ne!(three_turns, LoiterLimit::Time(3.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoiterLimit<T: RealField + Copy> {
    /// Complete once this many seconds have passed, $t \ge t_{\max} > 0$.
    Time(T),
    /// Complete once this many turns are swept about the center, $n \ge n_{\max} > 0$.
    ///
    /// Turns count in the orbit's direction, and a fraction of a turn is allowed.
    Turns(T),
}

/// How far a [`Loiter`] has got: the setpoint it returns.
///
/// Plain data, like [`CourseSetpoint`].
///
/// # Examples
///
/// ```
/// use orientate::vehicle::path::LoiterProgress;
///
/// let progress = LoiterProgress { elapsed: 12.0, turns: 0.4, complete: false };
/// assert!(!progress.complete);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoiterProgress<T: RealField + Copy> {
    /// The time $t$ since the first update, in seconds.
    pub elapsed: T,
    /// The turns $n$ swept about the center in the orbit's direction.
    ///
    /// Net of any swept the other way.
    pub turns: T,
    /// Whether the [`LoiterLimit`] has been reached.
    ///
    /// Once `true` it stays `true` until [`Guidance::reset`].
    pub complete: bool,
}

/// Loitering: circling an orbit's center for a time or a number of turns.
///
/// A vehicle that can't stop holds by circling. A `Loiter` doesn't steer: a path-following law
/// follows [`Loiter::orbit`], and the loiter reads the vehicle's position $p$ each update and
/// returns its [`LoiterProgress`]. The time $t$ counts from the first update. The turns are the
/// angle swept about the center $c$ in the orbit's direction $\lambda$,
///
/// ```math
/// n = \frac{1}{2\pi} \sum_k \lambda \operatorname{wrap}\left( \gamma_k - \gamma_{k-1} \right),
/// \qquad \gamma_k = \operatorname{atan2}\left( (p_k - c)_2, (p_k - c)_1 \right),
/// ```
///
/// counted only while the vehicle is at least half the radius from the center, where its
/// bearing $\gamma$ is well conditioned. A mission reaches a loiter waypoint at the center, so
/// the vehicle crosses that inner disk on its way out to the orbit, and a bearing that flips
/// there by up to half a turn is not counted. Turns swept the wrong way count against the
/// total. Update often enough that the vehicle moves less than half a turn about the center
/// between updates.
///
/// In a mission, a [`Sequencer`](crate::Sequencer) hold already gives a loiter for a time: follow
/// an orbit about the waypoint while the progress is
/// [`Progress::Holding`](crate::Progress::Holding). For turns, give the waypoint a hold time to
/// act as a timeout and call [`Sequencer::end_hold`](crate::Sequencer::end_hold) once the loiter
/// is complete.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::Turn;
/// use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit};
/// use orientate::{Guidance, GuidanceError};
///
/// let orbit = Orbit::new(Vector2::zeros(), 50.0, Turn::Positive)?;
/// let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(1.0))?;
/// // Around the orbit at 0.3 rad a step, one turn is complete after 21 steps.
/// let mut progress = loiter.update(&Vector2::new(50.0, 0.0), 1.0)?;
/// for step in 1..=21_u8 {
///     let bearing = 0.3 * f64::from(step);
///     progress = loiter.update(&(Vector2::new(bearing.cos(), bearing.sin()) * 50.0), 1.0)?;
///     assert_eq!(progress.complete, step == 21);
/// }
/// assert!((progress.turns - 6.3 / core::f64::consts::TAU).abs() < 1e-12);
/// assert_eq!(progress.elapsed, 21.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loiter<T: RealField + Copy> {
    orbit: Orbit<T>,
    limit: LoiterLimit<T>,
    /// `None` before the first update after `new` or `reset`.
    tally: Option<LoiterTally<T>>,
}

/// What a [`Loiter`] has counted so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoiterTally<T: RealField + Copy> {
    /// The bearing $\gamma$ at the last update, `None` if that was inside half the radius.
    bearing: Option<T>,
    /// The time $t$, a compensated sum (see `reference::compensated_sum`).
    elapsed: T,
    /// The rounding error carried by the time's compensated sum.
    elapsed_error: T,
    /// The swept angle $2\pi n$, a compensated sum of signed steps.
    swept_angle: T,
    /// The rounding error carried by the swept angle's compensated sum.
    swept_angle_error: T,
    /// Whether the limit has been reached.
    complete: bool,
}

impl<T: RealField + Copy> Loiter<T> {
    /// Creates a loiter about an orbit, before its first update.
    ///
    /// # Arguments
    ///
    /// * `orbit` - The orbit to circle: its center $c$, radius $\rho$ and direction $\lambda$.
    /// * `limit` - When the loiter is complete.
    ///
    /// # Returns
    ///
    /// The loiter, with nothing counted yet.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the limit is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not $> 0$, or is so many turns that
    /// $2\pi n_{\max}$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit};
    ///
    /// let orbit = Orbit::new(Vector2::zeros(), 50.0, Turn::Negative)?;
    /// assert!(Loiter::new(orbit, LoiterLimit::Time(60.0)).is_ok());
    /// assert_eq!(Loiter::new(orbit, LoiterLimit::Turns(0.0)), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(Loiter::new(orbit, LoiterLimit::Turns(f64::MAX)), Err(GuidanceError::InvalidParameter));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(orbit: Orbit<T>, limit: LoiterLimit<T>) -> Result<Self, GuidanceError> {
        match limit {
            LoiterLimit::Time(duration) => {
                positive(duration)?;
            }
            LoiterLimit::Turns(turns) => {
                if !(positive(turns)? * T::two_pi()).is_finite() {
                    return Err(GuidanceError::InvalidParameter);
                }
            }
        }
        Ok(Self {
            orbit,
            limit,
            tally: None,
        })
    }

    /// The orbit to follow while loitering.
    ///
    /// # Returns
    ///
    /// The orbit the loiter was built with.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit};
    ///
    /// let orbit = Orbit::new(Vector2::new(10.0, 20.0), 50.0, Turn::Positive)?;
    /// assert_eq!(Loiter::new(orbit, LoiterLimit::Time(30.0))?.orbit(), &orbit);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn orbit(&self) -> &Orbit<T> {
        &self.orbit
    }

    /// When the loiter is complete.
    ///
    /// # Returns
    ///
    /// The limit the loiter was built with.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit};
    ///
    /// let orbit = Orbit::new(Vector2::zeros(), 50.0, Turn::Positive)?;
    /// assert_eq!(Loiter::new(orbit, LoiterLimit::Turns(2.5))?.limit(), LoiterLimit::Turns(2.5));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn limit(&self) -> LoiterLimit<T> {
        self.limit
    }
}

impl<T: RealField + Copy> Guidance for Loiter<T> {
    type Scalar = T;
    type State = Vector2<T>;
    type Setpoint = LoiterProgress<T>;

    /// Advances the time by $\Delta t_k$ and the swept angle by the step in bearing, then checks
    /// the limit. The first update after `new` or `reset` counts nothing and records the
    /// bearing. Both sums are compensated, so a long loiter in `f32` neither drifts nor stalls.
    fn update(&mut self, position: &Vector2<T>, time_step: T) -> Result<LoiterProgress<T>, GuidanceError> {
        finite_vector(position)?;
        let time_step = positive(time_step)?;
        let offset = position - self.orbit.center;
        finite_vector(&offset)?;
        let half_radius = self.orbit.radius / (T::one() + T::one());
        // Scaled before the norm squares it, which would underflow on a tiny orbit. An overflow
        // to +inf is outside, as it should be.
        let bearing = (offset.unscale(half_radius).norm() >= T::one()).then(|| offset.y.atan2(offset.x));
        let tally = match self.tally {
            None => LoiterTally {
                bearing,
                elapsed: T::zero(),
                elapsed_error: T::zero(),
                swept_angle: T::zero(),
                swept_angle_error: T::zero(),
                complete: false,
            },
            Some(last) => {
                let (elapsed, elapsed_error) = compensated_sum(last.elapsed, time_step, last.elapsed_error);
                let swept_step = match (last.bearing, bearing) {
                    (Some(last_bearing), Some(bearing)) => {
                        self.orbit.turn.sign::<T>() * wrap_angle(bearing - last_bearing)
                    }
                    _ => T::zero(),
                };
                let (swept_angle, swept_angle_error) =
                    signed_compensated_sum(last.swept_angle, swept_step, last.swept_angle_error);
                LoiterTally {
                    bearing,
                    elapsed: finite(elapsed)?,
                    elapsed_error: finite(elapsed_error)?,
                    swept_angle: finite(swept_angle)?,
                    swept_angle_error: finite(swept_angle_error)?,
                    complete: last.complete,
                }
            }
        };
        let complete = tally.complete
            || match self.limit {
                LoiterLimit::Time(duration) => tally.elapsed >= duration,
                LoiterLimit::Turns(turns) => tally.swept_angle >= turns * T::two_pi(),
            };
        self.tally = Some(LoiterTally { complete, ..tally });
        Ok(LoiterProgress {
            elapsed: tally.elapsed,
            turns: tally.swept_angle / T::two_pi(),
            complete,
        })
    }

    fn reset(&mut self) {
        self.tally = None;
    }
}

/// Wraps the course and checks that the setpoint is finite.
fn checked_setpoint<T: RealField + Copy>(course: T, course_rate: T) -> Result<CourseSetpoint<T>, GuidanceError> {
    let setpoint = CourseSetpoint::new(wrap_angle(course), course_rate);
    if setpoint.is_finite() {
        Ok(setpoint)
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Evaluates the damped lookahead quotient $\Delta n / (w^2 + \Delta^2)$ without intermediate
/// overflow.
///
/// ```math
/// \frac{\Delta \, n}{w^2 + \Delta^2} =
/// \begin{cases}
///   \dfrac{n / (1 + (w / \Delta)^2)}{\Delta}, & |w| \le \Delta, \\[1em]
///   \dfrac{(n / w)(\Delta / w)}{1 + (\Delta / w)^2}, & |w| > \Delta.
/// \end{cases}
/// ```
///
/// When $|w| > \Delta$ and $n / w$ overflows, computes $(n (\Delta / w)) / w$ before dividing by
/// $1 + (\Delta / w)^2$.
pub(super) fn damped_quotient<T: RealField + Copy>(numerator: T, offset: T, scale: T) -> T {
    if offset.abs() <= scale {
        let ratio = offset / scale;
        let damping = T::one() + ratio * ratio;
        (numerator / damping) / scale
    } else {
        let inverse_ratio = scale / offset;
        let damping = T::one() + inverse_ratio * inverse_ratio;
        let quotient = numerator / offset;
        let scaled = if quotient.is_finite() {
            quotient * inverse_ratio
        } else {
            (numerator * inverse_ratio) / offset
        };
        scaled / damping
    }
}

/// Adds a step of either sign to a running sum, carrying each addition's rounding error into
/// the next (Kahan summation).
///
/// ```math
/// y = \delta - c, \qquad s' = s + y, \qquad c' = (s' - s) - y
/// ```
///
/// Unlike `reference::compensated_sum`, which keeps a clock from running backward, the sum may
/// fall. Returns $(s', c')$.
fn signed_compensated_sum<T: RealField + Copy>(sum: T, step: T, rounding_error: T) -> (T, T) {
    let corrected_step = step - rounding_error;
    let next = sum + corrected_step;
    (next, (next - sum) - corrected_step)
}

/// Scales a vector to unit length, dividing by its largest component first so that neither the
/// norm nor the quotient can overflow or underflow.
fn unit<T: RealField + Copy>(vector: &Vector2<T>) -> Result<Vector2<T>, GuidanceError> {
    finite_vector(vector)?;
    let scale = vector.amax();
    if scale == T::zero() {
        return Err(GuidanceError::InvalidParameter);
    }
    let scaled = vector.unscale(scale);
    Ok(scaled.unscale(scaled.norm()))
}

/// The unnormalized sinc function, $\operatorname{sinc}(x) = \sin(x) / x$ with
/// $\operatorname{sinc}(0) = 1$.
fn sinc<T: RealField + Copy>(angle: T) -> T {
    if angle == T::zero() {
        T::one()
    } else {
        angle.sin() / angle
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CourseRateLimiter, CourseSetpoint, IntegralLineOfSight, Line, LineOfSight, Loiter, LoiterLimit, Orbit, Path,
        PathPoint, PathState, PurePursuit, VectorField, signed_compensated_sum, sinc, unit,
    };
    use crate::vehicle::{Turn, VehicleState};
    use crate::{Guidance, GuidanceError};
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, PI, TAU};
    use nalgebra::Vector2;

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0)
    }

    fn state<P: Path<Scalar = f64>>(position: [f64; 2], velocity: [f64; 2], path: &P) -> PathState<f64> {
        PathState::new(
            &VehicleState::new(Vector2::from(position), Vector2::from(velocity)),
            path,
        )
        .unwrap()
    }

    fn first_axis() -> Line<f64> {
        Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0)).unwrap()
    }

    #[test]
    fn path_points_validate_and_normalize() {
        assert_eq!(
            PathPoint::new(Vector2::new(f64::NAN, 0.0), Vector2::x(), 0.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            PathPoint::new(Vector2::zeros(), Vector2::x(), f64::INFINITY),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            PathPoint::new(Vector2::zeros(), Vector2::new(f64::INFINITY, 0.0), 0.0),
            Err(GuidanceError::NonFinite)
        );
        // Huge and tiny tangents normalize without overflow or underflow.
        for tangent in [Vector2::new(1e308_f64, 1e308), Vector2::new(1e-320, 0.0)] {
            let point = PathPoint::new(Vector2::zeros(), tangent, 0.0).unwrap();
            assert!((point.tangent().norm() - 1.0).abs() < 1e-15);
        }
        assert_eq!(unit(&Vector2::new(0.0, -3.0)), Ok(Vector2::new(0.0, -1.0)));
    }

    #[test]
    fn lines_project_orthogonally_and_survive_overflowing_directions() {
        let line = Line::new(Vector2::new(1.0, 1.0), Vector2::new(1.0, 5.0)).unwrap();
        let point = line.project(&Vector2::new(-2.0, 10.0)).unwrap();
        assert_eq!(point.point(), &Vector2::new(1.0, 10.0));
        assert_eq!(point.tangent(), &Vector2::new(0.0, 1.0));
        // A direction whose difference overflows still has a direction.
        let wide = Line::new(Vector2::new(-1e308, 0.0), Vector2::new(1e308, 0.0)).unwrap();
        assert_eq!(wide.tangent(), &Vector2::new(1.0, 0.0));
        assert_eq!(
            Line::new(Vector2::new(f64::NAN, 0.0), Vector2::zeros()),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            Line::new(Vector2::zeros(), Vector2::new(0.0, f64::INFINITY)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            line.project(&Vector2::new(f64::NAN, 0.0)),
            Err(GuidanceError::NonFinite)
        );
        // Coincident ends have no direction, and are told apart from a bad parameter.
        let here = Vector2::new(1.0, 1.0);
        assert_eq!(Line::new(here, here), Err(GuidanceError::ZeroLength));
        // The along-track fraction is unclamped and survives an overflowing direction.
        assert_eq!(line.along_track_fraction(&Vector2::new(1.0, 1.0)), Ok(0.0));
        assert_eq!(line.along_track_fraction(&Vector2::new(1.0, 5.0)), Ok(1.0));
        assert_eq!(line.along_track_fraction(&Vector2::new(9.0, 9.0)), Ok(2.0));
        assert_eq!(line.along_track_fraction(&Vector2::new(1.0, -3.0)), Ok(-1.0));
        assert_eq!(
            line.along_track_fraction(&Vector2::new(f64::NAN, 0.0)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(wide.along_track_fraction(&Vector2::new(0.0, 0.0)), Ok(0.5));
        // A projection that overflows is refused.
        assert_eq!(wide.project(&Vector2::new(1e308, 0.0)), Err(GuidanceError::NonFinite));
        let diagonal = Line::new(Vector2::new(-1e308, -1e308), Vector2::new(0.0, 0.0)).unwrap();
        assert_eq!(
            diagonal.project(&Vector2::new(1e308, 1e308)),
            Err(GuidanceError::NonFinite)
        );
    }

    #[test]
    fn orbits_project_radially_with_signed_curvature() {
        let positive = Orbit::new(Vector2::new(1.0, 1.0), 2.0, Turn::Positive).unwrap();
        let point = positive.project(&Vector2::new(1.0, 5.0)).unwrap();
        assert_eq!(point.point(), &Vector2::new(1.0, 3.0));
        assert_eq!(point.tangent(), &Vector2::new(-1.0, 0.0));
        assert_eq!(point.curvature(), 0.5);
        assert_eq!(point.normal(), Vector2::new(0.0, -1.0));
        let negative = Orbit::new(Vector2::new(1.0, 1.0), 2.0, Turn::Negative).unwrap();
        let point = negative.project(&Vector2::new(1.0, 5.0)).unwrap();
        assert_eq!(point.tangent(), &Vector2::new(1.0, 0.0));
        assert_eq!(point.curvature(), -0.5);
        // At the center the projection is deterministic.
        let at_center = positive.project(&Vector2::new(1.0, 1.0)).unwrap();
        assert_eq!(at_center.point(), &Vector2::new(3.0, 1.0));
        assert_eq!(
            Orbit::new(Vector2::new(0.0, f64::NAN), 1.0, Turn::Positive),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            Orbit::new(Vector2::zeros(), f64::NAN, Turn::Positive),
            Err(GuidanceError::NonFinite)
        );
        let far = Orbit::new(Vector2::new(-1e308, 0.0), 1.0, Turn::Positive).unwrap();
        assert_eq!(far.project(&Vector2::new(1e308, 0.0)), Err(GuidanceError::NonFinite));
        let huge = Orbit::new(Vector2::new(1e308, 0.0), 1e308, Turn::Positive).unwrap();
        assert_eq!(huge.project(&Vector2::new(1.5e308, 0.0)), Err(GuidanceError::NonFinite));
        assert_eq!(
            positive.project(&Vector2::new(f64::INFINITY, 0.0)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            (positive.center(), positive.radius(), positive.turn()),
            (&Vector2::new(1.0, 1.0), 2.0, Turn::Positive)
        );
    }

    #[test]
    fn path_state_rates() {
        // Outside a positive orbit, moving tangentially: e = rho - d, and the closest point moves
        // slower than the vehicle by rho / d.
        let orbit = Orbit::new(Vector2::zeros(), 10.0, Turn::Positive).unwrap();
        let outside = state([20.0, 0.0], [0.0, 4.0], &orbit);
        assert_eq!(outside.cross_track_error(), -10.0);
        assert!(close(outside.path_course_rate(), 0.2));
        assert!(close(outside.path_course(), FRAC_PI_2));
        assert_eq!(outside.cross_track_rate(), 0.0);
        // Moving straight out: the error falls at the speed.
        assert_eq!(state([20.0, 0.0], [3.0, 0.0], &orbit).cross_track_rate(), -3.0);
        // At the center the path rate is undefined, so zero.
        assert_eq!(state([0.0, 0.0], [0.0, 4.0], &orbit).path_course_rate(), 0.0);
        // Nearly at the center the rate would overflow, so zero.
        let unit_orbit = Orbit::new(Vector2::zeros(), 1.0, Turn::Positive).unwrap();
        let nearly_centered = state([1e-16, 0.0], [0.0, 1e300], &unit_orbit);
        assert!(1.0 - nearly_centered.cross_track_error() > 0.0);
        assert_eq!(nearly_centered.path_course_rate(), 0.0);
        assert_eq!(state([1.0, 0.0], [0.0, 1.0], &first_axis()).path_course_rate(), 0.0);
        // A cross-track error that overflows is refused.
        let diagonal = Line::new(Vector2::zeros(), Vector2::new(1.0, 1.0)).unwrap();
        let far = VehicleState::new(Vector2::new(-1.5e308, 1.5e308), Vector2::zeros());
        assert_eq!(PathState::new(&far, &diagonal), Err(GuidanceError::NonFinite));
    }

    #[test]
    fn line_of_sight_course_and_feedforward() {
        let mut law = LineOfSight::new(20.0).unwrap();
        let setpoint = law
            .update(&state([0.0, 20.0], [0.0, -2.0], &first_axis()), 0.1)
            .unwrap();
        assert!(close(setpoint.course, -FRAC_PI_4));
        // d/dt(-atan(e / Delta)) = -Delta * de/dt / (e^2 + Delta^2) = -20 * -2 / 800.
        assert!(close(setpoint.course_rate, 0.05));
        // Far off the line, a right angle and no rate.
        let far = law
            .update(&state([0.0, -1e300], [0.0, 1.0], &first_axis()), 0.1)
            .unwrap();
        assert!(close(far.course, FRAC_PI_2));
        assert_eq!(far.course_rate, 0.0);
        assert_eq!(
            law.update(&state([0.0, 0.0], [0.0, 0.0], &first_axis()), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            law.update(&state([0.0, 0.0], [0.0, 0.0], &first_axis()), f64::NAN),
            Err(GuidanceError::NonFinite)
        );
        // A feedforward that overflows is refused.
        let mut short = LineOfSight::new(1e-300).unwrap();
        assert_eq!(
            short.update(&state([0.0, 0.0], [0.0, 1e300], &first_axis()), 0.1),
            Err(GuidanceError::NonFinite)
        );
        law.reset();
        assert_eq!(law.lookahead(), 20.0);
        // Wrapped across the back of the circle.
        let backward = Line::new(Vector2::zeros(), Vector2::new(-1.0, 0.0)).unwrap();
        let wrapped = law.update(&state([0.0, 20.0], [0.0, 0.0], &backward), 0.1).unwrap();
        assert!(close(wrapped.course, -0.75 * PI));
    }

    #[test]
    fn integral_line_of_sight_integrates_and_resets() {
        let mut law = IntegralLineOfSight::new(10.0, 0.5).unwrap();
        let held = state([0.0, 2.0], [1.0, 0.0], &first_axis());
        let first = law.update(&held, 0.1).unwrap();
        // With no integral yet the command is plain LOS, and the integral moves by
        // Delta e / (e^2 + Delta^2) dt.
        assert!(close(first.course, -(0.2_f64).atan()));
        assert!(close(law.cross_track_integral(), 10.0 * 2.0 / 104.0 * 0.1));
        let second = law.update(&held, 0.1).unwrap();
        assert!(second.course < first.course);
        assert!(second.course_rate < 0.0);
        let before = law;
        assert_eq!(law.update(&held, -1.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(law, before);
        law.reset();
        assert_eq!(law.cross_track_integral(), 0.0);
        assert_eq!((law.lookahead(), law.integral_gain()), (10.0, 0.5));
        assert_eq!(IntegralLineOfSight::new(f64::NAN, 0.5), Err(GuidanceError::NonFinite));
        // An integral that overflows is refused and leaves the law unchanged.
        let mut extreme = IntegralLineOfSight::new(1.0, f64::MIN_POSITIVE).unwrap();
        let off = state([0.0, 1.0], [0.0, 0.0], &first_axis());
        let overflowed = (0..10).any(|_| {
            let before = extreme;
            let result = extreme.update(&off, f64::MAX);
            result.is_err() && {
                assert_eq!(result, Err(GuidanceError::NonFinite));
                assert_eq!(extreme, before);
                true
            }
        });
        assert!(overflowed);
    }

    #[test]
    fn pure_pursuit_goal_points_and_arcs() {
        let mut law = PurePursuit::new(20.0).unwrap();
        let setpoint = law.update(&state([0.0, 10.0], [5.0, 0.0], &first_axis()), 0.1).unwrap();
        // The arc starts along the vehicle's course, and turns at 2 U sin(eta) / L with eta =
        // -30 degrees to the goal point.
        assert_eq!(setpoint.course, 0.0);
        assert!(close(setpoint.course_rate, 2.0 * 5.0 * (-FRAC_PI_6).sin() / 20.0));
        // Beyond one lookahead, not moving: point straight at the closest point.
        let far = law
            .update(&state([3.0, -50.0], [0.0, 0.0], &first_axis()), 0.1)
            .unwrap();
        assert!(close(far.course, FRAC_PI_2));
        assert_eq!(far.course_rate, 0.0);
        // On a positive orbit of radius 10 with a quarter-circle lookahead, from the orbit: the
        // goal point is a quarter turn on.
        let orbit = Orbit::new(Vector2::zeros(), 10.0, Turn::Positive).unwrap();
        let mut quarter = PurePursuit::new(10.0 * FRAC_PI_2).unwrap();
        let on_orbit = state([10.0, 0.0], [0.0, 1.0], &orbit);
        let goal = quarter.goal_point(&on_orbit).unwrap();
        assert!((goal - Vector2::new(0.0, 10.0)).norm() < 1e-12);
        // On the orbit the arc is the orbit: along the tangent at U / rho.
        let setpoint = quarter.update(&on_orbit, 0.1).unwrap();
        assert!(close(setpoint.course, FRAC_PI_2));
        assert!(close(setpoint.course_rate, 0.1));
        // A lookahead past half the orbit stops at its far side.
        let mut full = PurePursuit::new(10.0 * 2.0 * PI).unwrap();
        assert!((full.goal_point(&on_orbit).unwrap() - Vector2::new(-10.0, 0.0)).norm() < 1e-12);
        let across = full.update(&on_orbit, 0.1).unwrap();
        assert!(close(across.course, FRAC_PI_2));
        assert!(close(across.course_rate, 0.1));
        // A lookahead lost to rounding beside the position: steer along the path.
        let far_line = Line::new(Vector2::new(1e20, 0.0), Vector2::new(2e20, 0.0)).unwrap();
        let mut tiny = PurePursuit::new(1e-10).unwrap();
        assert_eq!(
            tiny.update(&state([1e20, 0.0], [1.0, 0.0], &far_line), 0.1),
            Ok(CourseSetpoint::new(0.0, 0.0))
        );
        // A goal point behind the vehicle: turn back at 2 U / d toward it, never fly on.
        let away = law
            .update(&state([0.0, 10.0], [-5.0, 1.0], &first_axis()), 0.1)
            .unwrap();
        let distance = (Vector2::new(10.0_f64 * 3.0_f64.sqrt(), 0.0) - Vector2::new(0.0, 10.0)).norm();
        assert!(close(away.course_rate, 2.0 * 26.0_f64.sqrt() / distance));
        // Directly behind, at the far side of an orbit: turn toward the path's direction.
        let negative_orbit = Orbit::new(Vector2::new(100.0, -50.0), 100.0, Turn::Negative).unwrap();
        let mut short = PurePursuit::new(60.0).unwrap();
        let behind = short
            .update(&state([500.0, -50.0], [5.0, 0.0], &negative_orbit), 0.1)
            .unwrap();
        // The path is 300 m off, beyond the 60 m lookahead: turn as for a point 60 m away.
        assert!(close(behind.course_rate, -2.0 * 5.0 / 60.0));
        // Directly behind and moving against the path's direction too: turn positively.
        let westward = Line::new(Vector2::new(1.0, -50.0), Vector2::new(0.0, -50.0)).unwrap();
        let reversed = short
            .update(&state([500.0, -50.0], [5.0, 0.0], &westward), 0.1)
            .unwrap();
        assert!(close(reversed.course_rate, 2.0 * 5.0 / 60.0));
        // Negative curvature bends the goal point the other way.
        let negative = Orbit::new(Vector2::zeros(), 10.0, Turn::Negative).unwrap();
        let goal = quarter.goal_point(&state([10.0, 0.0], [0.0, 0.0], &negative)).unwrap();
        assert!((goal - Vector2::new(0.0, -10.0)).norm() < 1e-12);
        assert_eq!(law.update(&on_orbit, 0.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(PurePursuit::new(f64::NAN), Err(GuidanceError::NonFinite));
        assert_eq!(law.lookahead(), 20.0);
        law.reset();
        // A goal point that overflows is refused.
        let mut long = PurePursuit::new(1e308).unwrap();
        let edge = Line::new(Vector2::new(1e308, 0.0), Vector2::new(1.1e308, 0.0)).unwrap();
        assert_eq!(
            long.update(&state([1e308, 0.0], [0.0, 0.0], &edge), 0.1),
            Err(GuidanceError::NonFinite)
        );
        // A line of sight that overflows, to the far side of a huge orbit, is refused.
        let huge = Orbit::new(Vector2::new(0.4e308, 0.0), 0.5e308, Turn::Positive).unwrap();
        let mut wide = PurePursuit::new(1.7e308).unwrap();
        assert_eq!(
            wide.update(&state([-1e308, 0.0], [0.0, 0.0], &huge), 0.1),
            Err(GuidanceError::NonFinite)
        );
    }

    #[test]
    fn vector_field_on_lines_and_orbits() {
        let mut law = VectorField::new(FRAC_PI_2, 0.1).unwrap();
        // With a right-angle approach the field is LOS with Delta = 1 / k.
        let mut line_of_sight = LineOfSight::new(10.0).unwrap();
        let sample = state([4.0, 7.0], [2.0, -1.0], &first_axis());
        let field = law.update(&sample, 0.1).unwrap();
        let reference = line_of_sight.update(&sample, 0.1).unwrap();
        assert!(close(field.course, reference.course));
        assert!(close(field.course_rate, reference.course_rate));
        // On a positive orbit, the paper's orbit field with k / rho = 0.1.
        let orbit = Orbit::new(Vector2::zeros(), 50.0, Turn::Positive).unwrap();
        let outside = law.update(&state([0.0, 80.0], [0.0, 0.0], &orbit), 0.1).unwrap();
        let bearing = FRAC_PI_2;
        let expected = bearing + FRAC_PI_2 + (0.1_f64 * 30.0).atan();
        assert!(close(outside.course, expected - 2.0 * PI));
        assert_eq!(VectorField::new(0.0, 0.1), Err(GuidanceError::InvalidParameter));
        assert_eq!(VectorField::new(1.0, f64::INFINITY), Err(GuidanceError::NonFinite));
        assert_eq!((law.approach_angle(), law.gain()), (FRAC_PI_2, 0.1));
        assert_eq!(law.update(&sample, -0.1), Err(GuidanceError::InvalidParameter));
        let mut steep = VectorField::new(1.0, 1e300).unwrap();
        assert_eq!(
            steep.update(&state([0.0, 0.0], [0.0, 1e300], &first_axis()), 0.1),
            Err(GuidanceError::NonFinite)
        );
        law.reset();
    }

    #[test]
    fn rate_limiter_turns_the_short_way_at_the_limit() {
        let mut limiter = CourseRateLimiter::new(1.0).unwrap();
        let first = limiter.update(&CourseSetpoint::new(3.0, 5.0), 0.1).unwrap();
        assert_eq!(first, CourseSetpoint::new(3.0, 1.0));
        // From 3 rad to -3 rad is 0.28 rad the short way, across pi.
        let across = limiter.update(&CourseSetpoint::new(-3.0, 0.0), 0.1).unwrap();
        assert!(close(across.course, 3.1));
        assert_eq!(across.course_rate, 1.0);
        let across = limiter.update(&CourseSetpoint::new(-3.0, 0.0), 0.1).unwrap();
        assert!(close(across.course, 3.2 - 2.0 * PI));
        // Within reach: the raw course, with its rate clamped.
        let within = limiter.update(&CourseSetpoint::new(-3.0, -0.2), 0.1).unwrap();
        assert!(close(within.course, -3.0));
        assert_eq!(within.course_rate, -0.2);
        let turning_back = limiter.update(&CourseSetpoint::new(-4.0, 0.0), 0.1).unwrap();
        assert!(close(turning_back.course, -3.1));
        assert_eq!(turning_back.course_rate, -1.0);
        let before = limiter;
        assert_eq!(
            limiter.update(&CourseSetpoint::new(f64::NAN, 0.0), 0.1),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            limiter.update(&CourseSetpoint::new(0.0, 0.0), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(limiter, before);
        limiter.reset();
        assert_eq!(
            limiter.update(&CourseSetpoint::new(1.0, 0.0), 0.1),
            Ok(CourseSetpoint::new(1.0, 0.0))
        );
        assert_eq!(limiter.max_course_rate(), 1.0);
        assert!(!CourseSetpoint::new(0.0, f64::INFINITY).is_finite());
        // A raw course too large to resolve a turn still moves the command by at most the limit.
        let mut slow = CourseRateLimiter::new(1e-6_f64).unwrap();
        let start = slow
            .update(&CourseSetpoint::new(-8_145.287_724_560_747, 0.0), 1e-3)
            .unwrap();
        let next = slow.update(&CourseSetpoint::new(-1.7e299, 0.0), 1e-3).unwrap();
        assert!((next.course - start.course).abs() <= 1e-9 + 1e-15);
        assert!(next.course > -PI && next.course <= PI);
    }

    /// A point on a circle of `radius` about `center` at `bearing`.
    fn on_circle(center: Vector2<f64>, radius: f64, bearing: f64) -> Vector2<f64> {
        center + Vector2::new(bearing.cos(), bearing.sin()) * radius
    }

    #[test]
    fn loiter_completes_on_time_and_stays_complete() {
        let orbit = Orbit::new(Vector2::new(5.0, 5.0), 20.0, Turn::Positive).unwrap();
        let mut loiter = Loiter::new(orbit, LoiterLimit::Time(1.0)).unwrap();
        let parked = Vector2::new(25.0, 5.0);
        let first = loiter.update(&parked, 0.4).unwrap();
        assert_eq!((first.elapsed, first.turns, first.complete), (0.0, 0.0, false));
        assert!(!loiter.update(&parked, 0.4).unwrap().complete);
        assert!(!loiter.update(&parked, 0.4).unwrap().complete);
        let done = loiter.update(&parked, 0.4).unwrap();
        assert!(close(done.elapsed, 1.2));
        assert!(done.complete && done.turns == 0.0);
        // Latched, whatever the vehicle does next.
        assert!(loiter.update(&Vector2::new(5.0, 5.0), 0.1).unwrap().complete);
        loiter.reset();
        assert!(!loiter.update(&parked, 0.4).unwrap().complete);
        assert_eq!(loiter.limit(), LoiterLimit::Time(1.0));
        assert_eq!(loiter.orbit(), &orbit);
    }

    #[test]
    fn loiter_counts_turns_in_the_orbits_direction() {
        let center = Vector2::new(-3.0, 7.0);
        let negative = Orbit::new(center, 10.0, Turn::Negative).unwrap();
        let mut loiter = Loiter::new(negative, LoiterLimit::Turns(1.5)).unwrap();
        // Negative steps count up on a negative orbit.
        let mut progress = loiter.update(&on_circle(center, 10.0, 0.0), 0.1).unwrap();
        for step in 1..=30_u8 {
            progress = loiter
                .update(&on_circle(center, 10.0, -0.1 * PI * f64::from(step)), 0.1)
                .unwrap();
            assert_eq!(progress.complete, step >= 30, "step {step}");
        }
        assert!(close(progress.turns, 1.5));
        // Steps the other way count against the total but don't undo completion.
        let back = loiter.update(&on_circle(center, 10.0, -2.9 * PI), 0.1).unwrap();
        assert!(close(back.turns, 1.45));
        assert!(back.complete);
    }

    #[test]
    fn loiter_ignores_the_bearing_inside_half_the_radius() {
        let orbit = Orbit::new(Vector2::zeros(), 40.0, Turn::Positive).unwrap();
        let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(1.0)).unwrap();
        // Starting at the center and crossing it: the half-turn flip in bearing is not counted.
        for position in [
            [0.0, 0.0],
            [-30.0, -0.1],
            [-10.0, -0.1],
            [10.0, 0.1],
            [30.0, 0.0],
            [40.0, 0.0],
        ] {
            let progress = loiter.update(&Vector2::from(position), 0.5).unwrap();
            assert_eq!(progress.turns, 0.0, "at {position:?}");
        }
        // Out on the orbit, a quarter turn counts.
        let quarter = loiter.update(&Vector2::new(0.0, 40.0), 0.5).unwrap();
        assert!(close(quarter.turns, 0.25));
        // Exactly half the radius out counts as outside.
        let edge = loiter.update(&Vector2::new(0.0, 20.0), 0.5).unwrap();
        assert!(close(edge.turns, 0.25));
    }

    #[test]
    fn loiter_rejects_bad_input_and_stays_unchanged() {
        let orbit = Orbit::new(Vector2::new(-1e308, 0.0), 1.0, Turn::Positive).unwrap();
        let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(2.0)).unwrap();
        let before = loiter;
        assert_eq!(
            loiter.update(&Vector2::new(f64::NAN, 0.0), 0.1),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            loiter.update(&Vector2::new(-1e308, 0.0), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        // An offset from the center that overflows.
        assert_eq!(
            loiter.update(&Vector2::new(1e308, 0.0), 0.1),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(loiter, before);
        // A time that overflows.
        let near = Vector2::new(-1e308, 2.0);
        loiter.update(&near, f64::MAX).unwrap();
        loiter.update(&near, f64::MAX).unwrap();
        let counted = loiter;
        assert_eq!(loiter.update(&near, f64::MAX), Err(GuidanceError::NonFinite));
        assert_eq!(loiter, counted);
        let center = Orbit::new(Vector2::zeros(), 1.0, Turn::Positive).unwrap();
        assert_eq!(
            Loiter::new(center, LoiterLimit::Time(f64::INFINITY)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            Loiter::new(center, LoiterLimit::Time(-1.0)),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            Loiter::new(center, LoiterLimit::Turns(f64::NAN)),
            Err(GuidanceError::NonFinite)
        );
    }

    #[test]
    fn long_loiter_in_f32_neither_drifts_nor_stalls() {
        // Ten turns at 0.2 rad/s, sampled at 1 kHz: 314 160 updates of 0.2 mrad and 1 ms.
        let orbit = Orbit::new(Vector2::new(100.0_f32, -50.0), 80.0, Turn::Positive).unwrap();
        let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(10.0)).unwrap();
        let center = Vector2::new(100.0, -50.0);
        let steps = 314_160_u32;
        let mut progress = loiter
            .update(&on_circle(center, 80.0, 0.0).cast::<f32>(), 1e-3)
            .unwrap();
        for step in 1..=steps {
            let bearing = 2e-4 * f64::from(step);
            progress = loiter
                .update(&on_circle(center, 80.0, bearing).cast::<f32>(), 1e-3)
                .unwrap();
        }
        let expected_turns = 2e-4 * f64::from(steps) / TAU;
        assert!(
            (f64::from(progress.turns) - expected_turns).abs() < 1e-4,
            "{}",
            progress.turns
        );
        assert!(
            (f64::from(progress.elapsed) - 314.16).abs() < 1e-3,
            "{}",
            progress.elapsed
        );
        assert!(progress.complete);
    }

    #[test]
    fn signed_compensated_sum_carries_rounding_both_ways() {
        let (mut sum, mut error) = (1e8_f32, 0.0);
        for _ in 0..1000 {
            (sum, error) = signed_compensated_sum(sum, 1.0, error);
        }
        assert_eq!(sum, 1.00001e8);
        for _ in 0..1000 {
            (sum, error) = signed_compensated_sum(sum, -1.0, error);
        }
        assert_eq!(sum, 1e8);
    }

    #[test]
    fn sinc_is_continuous_at_zero() {
        assert_eq!(sinc(0.0), 1.0);
        assert_eq!(sinc(1e-320), 1.0);
        assert!(close(sinc(FRAC_PI_2), 2.0 / PI));
    }

    #[test]
    fn works_in_f32() {
        let line = Line::new(Vector2::new(0.0_f32, 0.0), Vector2::new(1.0, 0.0)).unwrap();
        let vehicle = VehicleState::new(Vector2::new(0.0_f32, 10.0), Vector2::new(5.0, 0.0));
        let path_state = PathState::new(&vehicle, &line).unwrap();
        let setpoint = LineOfSight::new(10.0_f32).unwrap().update(&path_state, 0.1).unwrap();
        assert!((setpoint.course + core::f32::consts::FRAC_PI_4).abs() < 1e-6);
        assert!(
            IntegralLineOfSight::new(10.0_f32, 0.5)
                .unwrap()
                .update(&path_state, 0.1)
                .is_ok()
        );
        assert!(PurePursuit::new(20.0_f32).unwrap().update(&path_state, 0.1).is_ok());
        assert!(VectorField::new(1.0_f32, 0.1).unwrap().update(&path_state, 0.1).is_ok());
    }
}
