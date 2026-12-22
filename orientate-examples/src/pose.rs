//! A planar pose, position and heading, as a configuration space of the crate's own.
//!
//! orientate ships two configuration spaces, vectors and unit quaternions. [`PlanarPose`] adds
//! one: a point in $\mathbb{R}^2 \times SO(2)$. Implementing [`Configuration`] is all it takes for
//! waypoints, segments, missions and samplers to work on it.
//!
//! # Examples
//!
//! ```
//! use core::f64::consts::PI;
//! use nalgebra::Vector2;
//! use orientate::{Configuration, GuidanceError};
//! use orientate_examples::pose::PlanarPose;
//!
//! let start = PlanarPose::new(Vector2::zeros(), PI - 0.1);
//! let goal = PlanarPose::new(Vector2::new(1.0, 0.0), -PI + 0.1);
//! // Across the wrap, the turn is 0.2 rad, not 2 pi - 0.2.
//! assert!((goal.difference(&start).z - 0.2).abs() < 1e-12);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, Vector2, Vector3};
use orientate::Configuration;
use orientate::vehicle::wrap_angle;

// --8<-- [start:pose]
/// A position and a heading in the plane, $q = (p, \psi) \in \mathbb{R}^2 \times SO(2)$.
///
/// # Invariant
///
/// The heading of a finite pose is wrapped, $\psi \in (-\pi, \pi]$.
///
/// # Examples
///
/// ```
/// use core::f64::consts::PI;
/// use nalgebra::Vector2;
/// use orientate_examples::pose::PlanarPose;
///
/// let pose = PlanarPose::new(Vector2::new(1.0, 2.0), 1.5 * PI);
/// assert!((pose.heading() + PI / 2.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarPose<T: RealField + Copy> {
    position: Vector2<T>,
    heading: T,
}
// --8<-- [end:pose]

impl<T: RealField + Copy> PlanarPose<T> {
    /// Creates a pose, wrapping its heading.
    ///
    /// # Arguments
    ///
    /// * `position` - The position $p$.
    /// * `heading` - The heading $\psi$, in radians, from the first axis toward the second.
    ///
    /// # Returns
    ///
    /// The pose. A NaN or $\pm\infty$ is kept, and rejected by whatever reads the pose.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate_examples::pose::PlanarPose;
    ///
    /// assert_eq!(PlanarPose::new(Vector2::zeros(), 0.5).heading(), 0.5);
    /// ```
    pub fn new(position: Vector2<T>, heading: T) -> Self {
        Self {
            position,
            heading: wrap_angle(heading),
        }
    }

    /// The position.
    ///
    /// # Returns
    ///
    /// The position $p$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate_examples::pose::PlanarPose;
    ///
    /// assert_eq!(PlanarPose::new(Vector2::new(1.0, 2.0), 0.0).position().y, 2.0);
    /// ```
    pub const fn position(&self) -> &Vector2<T> {
        &self.position
    }

    /// The heading.
    ///
    /// # Returns
    ///
    /// The heading $\psi \in (-\pi, \pi]$, in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate_examples::pose::PlanarPose;
    ///
    /// assert_eq!(PlanarPose::new(Vector2::zeros(), -0.5).heading(), -0.5);
    /// ```
    pub const fn heading(&self) -> T {
        self.heading
    }
}

// --8<-- [start:configuration]
/// $\mathbb{R}^2 \times SO(2)$, with the heading difference taken the short way round.
///
/// ```math
/// q \boxminus q_0 = \begin{bmatrix} p - p_0 \\ \operatorname{wrap}(\psi - \psi_0) \end{bmatrix},
/// \qquad
/// q_0 \boxplus \delta = \left( p_0 + \delta_p, \ \operatorname{wrap}(\psi_0 + \delta_\psi) \right)
/// ```
impl<T: RealField + Copy> Configuration for PlanarPose<T> {
    type Scalar = T;
    type Tangent = Vector3<T>;

    fn difference(&self, base: &Self) -> Vector3<T> {
        let translation = self.position - base.position;
        let turn = wrap_angle(self.heading - base.heading);
        Vector3::new(translation.x, translation.y, turn)
    }

    fn retract(&self, tangent: &Vector3<T>) -> Self {
        Self::new(self.position + tangent.xy(), self.heading + tangent.z)
    }

    fn is_finite(&self) -> bool {
        self.position.iter().all(ComplexField::is_finite) && self.heading.is_finite()
    }

    fn origin() -> Self {
        Self {
            position: Vector2::zeros(),
            heading: T::zero(),
        }
    }
}
// --8<-- [end:configuration]

#[cfg(test)]
mod tests {
    use super::PlanarPose;
    use core::f64::consts::PI;
    use nalgebra::{Vector2, Vector3};
    use orientate::{Configuration, GuidanceError, LinearSegment, Reference, Waypoint};

    #[test]
    fn retract_undoes_difference() {
        let base = PlanarPose::new(Vector2::new(1.0, -2.0), 3.0);
        for heading in [-3.0, -1.0, 0.0, 2.5, PI] {
            let pose = PlanarPose::new(Vector2::new(-4.0, 0.5), heading);
            let returned = base.retract(&pose.difference(&base));
            assert!(returned.difference(&pose).norm() < 1e-12, "{returned:?}");
        }
        assert_eq!(base.difference(&base), Vector3::zeros());
    }

    #[test]
    fn a_segment_turns_the_short_way_through_the_wrap() {
        let start = PlanarPose::new(Vector2::zeros(), 170_f64.to_radians());
        let goal = PlanarPose::new(Vector2::new(1.0, 0.0), -170_f64.to_radians());
        let segment = LinearSegment::minimum_jerk(start, goal, 2.0).unwrap();
        let middle = segment.sample(1.0).unwrap();
        assert!((middle.position.heading().abs() - PI).abs() < 1e-12);
        assert!(middle.velocity.z > 0.0);
        assert!((segment.displacement().z - 20_f64.to_radians()).abs() < 1e-12);
        assert!(segment.sample(2.0).unwrap().position.difference(&goal).norm() < 1e-12);
    }

    #[test]
    fn a_non_finite_pose_is_rejected() {
        let lost = PlanarPose::new(Vector2::zeros(), f64::NAN);
        assert_eq!(Waypoint::new(lost, 0.1), Err(GuidanceError::NonFinite));
    }
}
