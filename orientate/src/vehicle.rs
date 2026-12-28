//! Vehicle guidance: laws that steer a vehicle along a path or onto a target.
//!
//! Vehicle laws work on plain vectors, like the core: a position and a ground velocity in
//! `SVector<T, N>`, whose axes mean whatever the caller's frame says (north and east, east and
//! north, a local tangent plane). There are no frame types (docs/design.md, decision 24). In the
//! plane, angles are measured from the first axis toward the second, so a course $\chi$ points
//! along $(\cos \chi, \sin \chi)$:
//!
//! ```math
//! \chi = \operatorname{atan2}(v_2, v_1)
//! ```
//!
//! In (north, east) that is the compass course, clockwise from north seen from above; in
//! (east, north) it is the mathematical angle, counterclockwise from east. [`Turn::Positive`]
//! turns the same way.
//!
//! Path following is **planar**: [`path`] laws read a two-dimensional position and velocity, so
//! [`PathState::new`](path::PathState::new) takes a `VehicleState<T, 2>` and a [`Line`](path::Line)
//! is a line in the plane. That is the usual case (a vehicle follows a horizontal path and
//! commands altitude or depth separately), but it is a deliberate restriction, not an oversight:
//! a signed cross-track error and a single course exist only in the plane (decision 34). For a
//! vehicle with a third axis, project the position and velocity onto the horizontal plane for
//! the path law, and command the remaining axis separately: along a leg, interpolate it between
//! the leg's ends at [`Line::along_track_fraction`](path::Line::along_track_fraction), or follow
//! it with its own segment. [`VehicleState`] itself is generic over the dimension because the
//! homing laws in [`pronav`] work in any $N \ge 2$ dimensions; only `course()` and the path laws
//! are planar.
//!
//! - [`dubins`]: shortest curvature-bounded Dubins paths between planar poses
//! - [`formation`]: single-follower leader-tracking guidance for planar formations
//! - [`path`]: paths, and the laws that follow them: LOS and ILOS, pure pursuit, vector field,
//!   with loitering missions
//! - [`pronav`]: proportional navigation and terminal-angle guidance for intercept and homing
//!
//! # Examples
//!
//! A vehicle at the origin moving along the second axis has a course of $\pi / 2$:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::vehicle::VehicleState;
//!
//! let vehicle = VehicleState::new(Vector2::zeros(), Vector2::new(0.0, 3.0));
//! let course = vehicle.course().ok_or("stationary")?;
//! assert!((course - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
//! # Ok::<(), &str>(())
//! ```

pub mod dubins;
pub mod formation;
pub mod path;
pub mod pronav;

use nalgebra::{ComplexField, RealField, SVector};

/// A vehicle's position and ground velocity.
///
/// Plain data, like [`Setpoint`](crate::Setpoint): the fields are public and nothing is checked
/// until a law reads it. Laws reject a NaN or $\pm\infty$ with
/// [`GuidanceError::NonFinite`](crate::GuidanceError::NonFinite). The velocity is over the
/// ground, so it includes any wind or current.
///
/// The dimension $N$ is generic because the homing laws in [`pronav`] work in any
/// $N \ge 2$ dimensions. Path following is planar (see the [module docs](self)): a
/// `VehicleState<T, 3>` has no `course()` and cannot make a
/// [`PathState`](path::PathState); project its position and velocity onto the horizontal plane
/// for a path law, and command the third axis separately.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
///
/// let vehicle = VehicleState::new(Vector2::new(10.0, 5.0), Vector2::new(1.0, 1.0));
/// assert_eq!(vehicle.position.x, 10.0);
/// assert!(vehicle.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct VehicleState<T: RealField + Copy, const N: usize> {
    /// The position $p$.
    pub position: SVector<T, N>,
    /// The ground velocity $v = \dot{p}$.
    pub velocity: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> VehicleState<T, N> {
    /// Creates a vehicle state from its position and ground velocity.
    ///
    /// # Arguments
    ///
    /// * `position` - The position $p$.
    /// * `velocity` - The ground velocity $v$.
    ///
    /// # Returns
    ///
    /// The state, unchecked. Use [`VehicleState::is_finite`] if the inputs are untrusted.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use orientate::vehicle::VehicleState;
    ///
    /// let vehicle = VehicleState::new(Vector3::new(0.0, 0.0, -100.0), Vector3::new(20.0, 0.0, 0.0));
    /// assert_eq!(vehicle.velocity.x, 20.0);
    /// ```
    pub const fn new(position: SVector<T, N>, velocity: SVector<T, N>) -> Self {
        Self { position, velocity }
    }

    /// Checks that every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component of the position or velocity is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    ///
    /// assert!(VehicleState::new(Vector2::new(1.0, 2.0), Vector2::zeros()).is_finite());
    /// assert!(!VehicleState::new(Vector2::new(f64::NAN, 2.0), Vector2::zeros()).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.position
            .iter()
            .chain(self.velocity.iter())
            .all(ComplexField::is_finite)
    }
}

impl<T: RealField + Copy> VehicleState<T, 2> {
    /// The course over the ground, the direction of the ground velocity.
    ///
    /// ```math
    /// \chi = \operatorname{atan2}(v_2, v_1)
    /// ```
    ///
    /// # Returns
    ///
    /// The course $\chi \in (-\pi, \pi]$, or `None` if the vehicle is not moving or its velocity
    /// is not finite, since then it has no direction.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    ///
    /// let moving = VehicleState::new(Vector2::zeros(), Vector2::new(-2.0, 0.0));
    /// assert_eq!(moving.course(), Some(core::f64::consts::PI));
    /// assert_eq!(VehicleState::new(Vector2::zeros(), Vector2::<f64>::zeros()).course(), None);
    /// ```
    pub fn course(&self) -> Option<T> {
        let (first, second) = (self.velocity.x, self.velocity.y);
        let moving = (first != T::zero() || second != T::zero()) && first.is_finite() && second.is_finite();
        moving.then(|| wrap_angle(second.atan2(first)))
    }
}

/// The direction of a turn in the plane.
///
/// A positive turn rotates the first axis toward the second: counterclockwise seen from above
/// in (east, north), clockwise seen from above in (north, east). Its sign $\lambda$ is $+1$ for
/// [`Turn::Positive`] and $-1$ for [`Turn::Negative`].
///
/// # Examples
///
/// ```
/// use orientate::vehicle::Turn;
///
/// assert_eq!(Turn::Positive.sign::<f64>(), 1.0);
/// assert_eq!(Turn::Negative.sign::<f32>(), -1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Turn {
    /// From the first axis toward the second, $\lambda = +1$.
    Positive,
    /// From the second axis toward the first, $\lambda = -1$.
    Negative,
}

impl Turn {
    /// The turn's sign $\lambda$.
    ///
    /// # Returns
    ///
    /// $+1$ for a positive turn and $-1$ for a negative one.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::vehicle::Turn;
    ///
    /// let turn_rate = Turn::Negative.sign::<f64>() * 0.2;
    /// assert_eq!(turn_rate, -0.2);
    /// ```
    pub fn sign<T: RealField + Copy>(self) -> T {
        match self {
            Self::Positive => T::one(),
            Self::Negative => -T::one(),
        }
    }
}

/// Wraps an angle into $(-\pi, \pi]$.
///
/// ```math
/// \operatorname{wrap}(\theta) = \theta - 2\pi \operatorname{round}\!\left( \frac{\theta}{2\pi} \right)
/// ```
///
/// with the boundary moved so that $-\pi$ maps to $\pi$. Past about $2^{52}$ turns the product
/// $2\pi \operatorname{round}(\cdot)$ rounds by more than a turn, so there the exact floating-point
/// remainder $\theta \bmod 2\pi$ is used instead: the angle then means nothing finer than a turn,
/// but the result stays in range. A non-finite angle gives a NaN.
///
/// Public so that simulators and tests wrap headings with exactly the function the guidance
/// laws use.
///
/// # Arguments
///
/// * `angle` - The angle $\theta$, in rad.
///
/// # Returns
///
/// The wrapped angle, in rad, in $(-\pi, \pi]$.
///
/// # Examples
///
/// ```
/// use core::f64::consts::PI;
/// use orientate::vehicle::wrap_angle;
///
/// assert_eq!(wrap_angle(-PI), PI);
/// assert!((wrap_angle(3.0 * PI / 2.0) + PI / 2.0).abs() < 1e-15);
/// ```
pub fn wrap_angle<T: RealField + Copy>(angle: T) -> T {
    let full_turn = T::two_pi();
    let nearest = angle - full_turn * (angle / full_turn).round();
    let reduced = if nearest.abs() <= full_turn {
        nearest
    } else {
        angle % full_turn
    };
    if reduced <= -T::pi() {
        reduced + full_turn
    } else if reduced > T::pi() {
        reduced - full_turn
    } else {
        reduced
    }
}

#[cfg(test)]
mod tests {
    use super::{Turn, VehicleState, wrap_angle};
    use core::f64::consts::{FRAC_PI_2, PI};
    use nalgebra::{Vector2, Vector3};

    #[test]
    fn wraps_into_the_half_open_interval() {
        for (angle, expected) in [
            (0.0, 0.0),
            (PI, PI),
            (-PI, PI),
            (3.0 * PI, PI),
            (-3.0 * PI, PI),
            (1.5 * PI, -FRAC_PI_2),
            (-1.5 * PI, FRAC_PI_2),
            (2.0 * PI + 0.25, 0.25),
            (-0.25, -0.25),
        ] {
            let wrapped = wrap_angle(angle);
            assert!((wrapped - expected).abs() < 1e-12, "{angle} -> {wrapped}");
            assert!(wrapped > -PI && wrapped <= PI);
        }
        assert!(wrap_angle(f64::NAN).is_nan());
        assert!(wrap_angle(f64::INFINITY).is_nan());
        assert!((wrap_angle(-core::f32::consts::PI) - core::f32::consts::PI).abs() < 1e-6);
        // Angles too large to resolve a turn still land in range.
        for angle in [1.7e299, -1.7e299, f64::MAX, f64::MIN, 1e20, 3e17] {
            let wrapped = wrap_angle(angle);
            assert!(wrapped > -PI && wrapped <= PI, "{angle} -> {wrapped}");
        }
        assert!(wrap_angle(f32::MAX).abs() <= core::f32::consts::PI);
    }

    #[test]
    fn course_needs_motion() {
        let state = VehicleState::new(Vector2::zeros(), Vector2::new(1.0, -1.0));
        assert!((state.course().unwrap() + PI / 4.0).abs() < 1e-12);
        assert_eq!(
            VehicleState::new(Vector2::zeros(), Vector2::new(f64::NAN, 1.0)).course(),
            None
        );
        assert_eq!(
            VehicleState::new(Vector2::zeros(), Vector2::new(1.0, f64::INFINITY)).course(),
            None
        );
        assert!(!VehicleState::new(Vector3::zeros(), Vector3::new(0.0, 0.0, f64::INFINITY)).is_finite());
    }

    #[test]
    fn turn_signs() {
        assert!(Turn::Positive.sign::<f64>() > 0.0);
        assert!(Turn::Negative.sign::<f64>() < 0.0);
    }
}
