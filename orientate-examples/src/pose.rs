//! A planar pose, position and heading, as a configuration space of the crate's own.
//!
//! orientate ships vectors, `So2`, and `So3` from `estimate`. [`PlanarPose`] composes two of them
//! into a product manifold: $\mathbb{R}^2 \times SO(2)$. Implementing [`Manifold`] and
//! [`Configuration`] is all it takes for waypoints, segments, missions and samplers to work on it.
//!
//! # Examples
//!
//! ```
//! use core::f64::consts::PI;
//! use estimate::manifold::Manifold;
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate_examples::pose::PlanarPose;
//!
//! let start = PlanarPose::new(Vector2::zeros(), PI - 0.1);
//! let goal = PlanarPose::new(Vector2::new(1.0, 0.0), -PI + 0.1);
//! // Across the wrap, the turn is 0.2 rad, not 2 pi - 0.2.
//! assert!((goal.boxminus(&start).z - 0.2).abs() < 1e-12);
//! # Ok::<(), GuidanceError>(())
//! ```

use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use nalgebra::{RealField, U3, Vector1, Vector2, Vector3};
use orientate::Configuration;

// --8<-- [start:pose]
/// A position and a heading in the plane, $q = (p, \psi) \in \mathbb{R}^2 \times SO(2)$.
///
/// # Invariant
///
/// The heading is stored as an [`So2<T>`] unit complex number, so $\psi$ and $\psi + 2\pi$ are
/// the same rotation and [`heading`](PlanarPose::heading) returns it in $(-\pi, \pi]$.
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanarPose<T: RealField + Copy> {
    position: Vector2<T>,
    heading: So2<T>,
}
// --8<-- [end:pose]

impl<T: RealField + Copy> PlanarPose<T> {
    /// Creates a pose from a position and a heading angle in radians.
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
    /// assert!((PlanarPose::new(Vector2::zeros(), 0.5_f64).heading() - 0.5).abs() < 1e-15);
    /// ```
    pub fn new(position: Vector2<T>, heading: T) -> Self {
        Self {
            position,
            heading: So2::from_radians(heading),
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
    /// assert!((PlanarPose::new(Vector2::zeros(), -0.5_f64).heading() + 0.5).abs() < 1e-15);
    /// ```
    pub fn heading(&self) -> T {
        self.heading.radians()
    }
}

// --8<-- [start:configuration]
/// $\mathbb{R}^2 \times SO(2)$, delegating position to `Vector2` and heading to `So2`.
///
/// ```math
/// q \boxminus q_0 = \begin{bmatrix} p - p_0 \\ \psi \boxminus \psi_0 \end{bmatrix},
/// \qquad
/// q_0 \boxplus \delta = \left( p_0 + \delta_p, \ \psi_0 \boxplus \delta_\psi \right)
/// ```
impl<T: RealField + Copy> Manifold for PlanarPose<T> {
    type Scalar = T;
    type Dim = U3;

    fn boxplus(&self, delta: &Vector3<T>) -> Self {
        Self {
            position: self.position.boxplus(&delta.xy()),
            heading: self.heading.boxplus(&Vector1::new(delta.z)),
        }
    }

    fn boxminus(&self, base: &Self) -> Vector3<T> {
        let translation = self.position.boxminus(&base.position);
        let turn = self.heading.boxminus(&base.heading);
        Vector3::new(translation.x, translation.y, turn.x)
    }
}

impl<T: RealField + Copy> Configuration for PlanarPose<T> {
    fn is_finite(&self) -> bool {
        self.position.is_finite() && self.heading.is_finite()
    }

    fn origin() -> Self {
        Self {
            position: Vector2::zeros(),
            heading: So2::identity(),
        }
    }

    fn is_valid(&self) -> bool {
        self.heading.is_valid()
    }
}
// --8<-- [end:configuration]

#[cfg(test)]
mod tests {
    use super::PlanarPose;
    use core::f64::consts::PI;
    use estimate::manifold::{Manifold, axioms};
    use nalgebra::{Vector2, Vector3};
    use orientate::{GuidanceError, LinearSegment, Reference, Waypoint};

    #[test]
    fn satisfies_manifold_axioms() {
        let base = PlanarPose::new(Vector2::new(1.0, -2.0), 3.0);
        for heading in [-3.0, -1.0, 0.0, 2.5, PI] {
            let pose = PlanarPose::new(Vector2::new(-4.0, 0.5), heading);
            axioms::check(&base, &pose, &Vector3::new(0.5, -0.25, 0.4), 1e-12).unwrap();
        }
        assert_eq!(base.boxminus(&base), Vector3::zeros());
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
        assert!(segment.sample(2.0).unwrap().position.boxminus(&goal).norm() < 1e-12);
    }

    #[test]
    fn a_non_finite_pose_is_rejected() {
        let lost = PlanarPose::new(Vector2::zeros(), f64::NAN);
        assert_eq!(Waypoint::new(lost, 0.1), Err(GuidanceError::NonFinite));
    }
}
