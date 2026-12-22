//! The [`Configuration`] trait: the space the core's waypoints, segments and missions move in.
//!
//! A configuration is a point $q$ on an [`estimate::manifold::Manifold`] $\mathcal{M}$ whose
//! tangent space is $\mathbb{R}^n$. Two operations from [`Manifold`] connect them:
//!
//! ```math
//! q \boxminus q_0 \in \mathbb{R}^n \quad \text{(boxminus)}, \qquad
//! q_0 \boxplus \delta \in \mathcal{M} \quad \text{(boxplus)}
//! ```
//!
//! For a vector space they are plain subtraction and addition. For rotations they are the
//! logarithm and exponential maps. Everything the core does with configurations goes through
//! them: a straight segment is $q(t) = q_0 \boxplus (\Delta s(t))$ with
//! $\Delta = q_f \boxminus q_0$, and a waypoint is reached when
//! $\lVert q \boxminus q_i \rVert \le R$.
//!
//! [`Configuration`] extends [`Manifold`] with what embedded guidance adds: `Copy`, `PartialEq`,
//! `Debug`, finiteness and representation checks ([`is_finite`](Configuration::is_finite),
//! [`is_valid`](Configuration::is_valid)), a fixed-capacity storage filler
//! ([`origin`](Configuration::origin)), and exact-endpoint interpolation
//! ([`interpolate`](Configuration::interpolate)).
//!
//! Implementations are provided for `OVector<T, D>` (covering every `SVector<T, N>`: positions,
//! joint angles), [`So2<T>`] (planar heading), and [`So3<T, P>`] (3-D orientation, with [`Right`]
//! body-frame or [`Left`] world-frame perturbations). Implement [`Manifold`] and [`Configuration`]
//! for your own space to use both `estimate` and `orientate` with it.
//!
//! # Examples
//!
//! The same operations on a vector, a planar heading, and a 3-D rotation:
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use estimate::manifold::Manifold;
//! use estimate::manifold::so2::So2;
//! use estimate::manifold::so3::{Right, So3};
//! use nalgebra::{Vector2, Vector3};
//!
//! let start = Vector2::new(1.0, 2.0);
//! let goal = Vector2::new(4.0, 6.0);
//! assert_eq!(goal.boxminus(&start), Vector2::new(3.0, 4.0));
//! assert_eq!(start.boxplus(&Vector2::new(3.0, 4.0)), goal);
//!
//! let heading = So2::from_radians(FRAC_PI_2);
//! assert!((heading.boxminus(&So2::identity()).x - FRAC_PI_2).abs() < 1e-15);
//!
//! let level: So3<f64, Right> = So3::identity();
//! let yawed: So3<f64, Right> = So3::from_axis_radians(&Vector3::z_axis(), FRAC_PI_2);
//! let rotation = yawed.boxminus(&level);
//! assert!((rotation - Vector3::z() * FRAC_PI_2).norm() < 1e-15);
//! assert!(level.boxplus(&rotation).unit_quaternion().angle_to(yawed.unit_quaternion()) < 1e-15);
//! ```

use core::fmt::Debug;

use nalgebra::allocator::Allocator;
use nalgebra::{
    ComplexField, DefaultAllocator, DimName, OVector, Owned, Quaternion, RealField, UnitQuaternion, Vector2,
};

pub use estimate::manifold::so2::So2;
pub use estimate::manifold::so3::{Left, Perturbation, Right, So3};
pub use estimate::manifold::{Manifold, Tangent};

use crate::time_scaling::constant;

/// A point on a [`Manifold`] with the safety and storage operations the core needs.
///
/// [`Manifold::boxminus`] and [`Manifold::boxplus`] are inverses near a point,
/// $q_0 \boxplus (q \boxminus q_0) = q$. Because `Configuration` extends `estimate`'s
/// [`Manifold`], any state type shared with `estimate` uses one $\boxplus$/$\boxminus$
/// implementation.
///
/// # For implementors
///
/// - Implement [`Manifold`] first; its tangent is [`Tangent<Self>`], an
///   `OVector<Self::Scalar, Self::Dim>` with static dimension `Dim: DimName`.
/// - `boxminus` and `boxplus` never panic. For finite inputs they may still overflow; the core
///   checks every result it uses and reports a non-finite one as an error.
/// - [`origin`](Configuration::origin) is any fixed point of the space. The core fills unused
///   slots of its fixed-capacity storage with it, and never exposes them.
/// - Override [`is_valid`](Configuration::is_valid) if the representation has a constraint, such
///   as a unit norm.
///
/// # Examples
///
/// A point on a circle, stored as an angle and wrapped to $(-\pi, \pi]$:
///
/// ```
/// use core::f64::consts::PI;
/// use estimate::manifold::Manifold;
/// use nalgebra::{U1, Vector1};
/// use orientate::{Configuration, GuidanceError, Waypoint};
///
/// #[derive(Debug, Clone, Copy, PartialEq)]
/// struct Angle(f64);
///
/// fn wrap(angle: f64) -> f64 {
///     PI - (PI - angle).rem_euclid(2.0 * PI)
/// }
///
/// impl Manifold for Angle {
///     type Scalar = f64;
///     type Dim = U1;
///
///     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
///         Self(wrap(self.0 + delta.x))
///     }
///
///     fn boxminus(&self, base: &Self) -> Vector1<f64> {
///         Vector1::new(wrap(self.0 - base.0))
///     }
/// }
///
/// impl Configuration for Angle {
///     fn is_finite(&self) -> bool {
///         self.0.is_finite()
///     }
///
///     fn origin() -> Self {
///         Self(0.0)
///     }
/// }
///
/// // Across the wrap, the waypoint is 0.2 rad away, not 2 pi - 0.2.
/// let waypoint = Waypoint::new(Angle(PI - 0.1), 0.25)?;
/// assert!(waypoint.is_reached(&Angle(-PI + 0.1))?);
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait Configuration: Manifold + Copy + PartialEq + Debug
where
    Self::Scalar: Copy,
    DefaultAllocator: Allocator<Self::Dim>,
{
    /// Checks that every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::Configuration;
    ///
    /// assert!(Vector2::new(1.0, 2.0).is_finite());
    /// assert!(!Configuration::is_finite(&Vector2::new(1.0, f64::NAN)));
    /// ```
    fn is_finite(&self) -> bool;

    /// A fixed point of the space: zero for a vector, the identity for a rotation.
    ///
    /// # Returns
    ///
    /// The same configuration on every call.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so2::So2;
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::Vector3;
    /// use orientate::Configuration;
    ///
    /// assert_eq!(<Vector3<f64> as Configuration>::origin(), Vector3::zeros());
    /// assert_eq!(<So2<f64> as Configuration>::origin(), So2::identity());
    /// assert_eq!(<So3<f32, Right> as Configuration>::origin(), So3::identity());
    /// ```
    fn origin() -> Self;

    /// Checks the representation's own constraint, for a finite configuration.
    ///
    /// The core calls it on every configuration it is given, after
    /// [`is_finite`](Configuration::is_finite), and rejects one that fails with
    /// `GuidanceError::InvalidParameter`. The default is `true`, for representations with no
    /// constraint, such as a vector.
    ///
    /// # Returns
    ///
    /// `true` if the configuration satisfies the constraint: for [`So2`] or [`So3`], a unit norm
    /// within $\sqrt{\epsilon}$ of 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::{Quaternion, UnitQuaternion};
    /// use orientate::Configuration;
    ///
    /// assert!(So3::<f64, Right>::identity().is_valid());
    /// let stretched = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
    ///     2.0, 0.0, 0.0, 0.0,
    /// )));
    /// assert!(!stretched.is_valid());
    /// ```
    fn is_valid(&self) -> bool {
        true
    }

    /// The configuration a fraction $s$ of the way from `self` to `goal`.
    ///
    /// ```math
    /// q(s) = q_0 \boxplus \left( (q_f \boxminus q_0) \, s \right)
    /// ```
    ///
    /// Override it to make the ends exact: the provided version returns $q_0$ to rounding at
    /// $s = 0$ and $q_f$ to rounding at $s = 1$. The provided implementations for vectors, [`So2`],
    /// and [`So3`] are exact at both ends.
    ///
    /// # Arguments
    ///
    /// * `goal` - The configuration $q_f$ at $s = 1$.
    /// * `fraction` - The fraction $s$, normally in $[0, 1]$.
    ///
    /// # Returns
    ///
    /// The configuration $q(s)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::Configuration;
    ///
    /// let start = Vector2::new(0.0, 4.0);
    /// let goal = Vector2::new(1.0, -2.0);
    /// assert_eq!(start.interpolate(&goal, 1.0), goal);
    /// assert_eq!(start.interpolate(&goal, 0.5), Vector2::new(0.5, 1.0));
    /// ```
    #[must_use]
    fn interpolate(&self, goal: &Self, fraction: Self::Scalar) -> Self {
        self.boxplus(&goal.boxminus(self).scale(fraction))
    }
}

/// $\mathbb{R}^N$: `OVector<T, D>` (covering every `SVector<T, N>`), delegating $\boxplus$ and
/// $\boxminus$ to `estimate::manifold::euclidean`.
impl<T, D> Configuration for OVector<T, D>
where
    T: RealField + Copy,
    D: DimName,
    DefaultAllocator: Allocator<D>,
    Owned<T, D>: Copy,
{
    fn is_finite(&self) -> bool {
        self.iter().all(ComplexField::is_finite)
    }

    fn origin() -> Self {
        Self::zeros()
    }

    /// $q_0 (1 - s) + q_f s$, which is exactly $q_0$ at $s = 0$ and exactly $q_f$ at $s = 1$.
    fn interpolate(&self, goal: &Self, fraction: T) -> Self {
        self * (T::one() - fraction) + goal * fraction
    }
}

/// $SO(2)$ as unit complex numbers via [`estimate::manifold::so2::So2`].
///
/// ```math
/// q \boxminus q_0 = \operatorname{Log}(q_0^{-1} q) \in (-\pi, \pi], \qquad
/// q_0 \boxplus \delta = q_0 \cdot \operatorname{Exp}(\delta)
/// ```
impl<T: RealField + Copy> Configuration for So2<T> {
    fn is_finite(&self) -> bool {
        let complex = self.unit_complex();
        complex.re.is_finite() && complex.im.is_finite()
    }

    fn origin() -> Self {
        Self::identity()
    }

    /// Unit length to within $\sqrt{\epsilon}$,
    /// $\left| \lVert z \rVert - 1 \right| \le \sqrt{\epsilon}$.
    fn is_valid(&self) -> bool {
        let complex = self.unit_complex();
        (Vector2::new(complex.re, complex.im).norm() - T::one()).abs() <= T::default_epsilon().sqrt()
    }

    /// Geodesic interpolation from the nearer end: $q_0 \boxplus (\delta s)$ for
    /// $s \le \tfrac{1}{2}$ and $q_f \boxplus (\delta (s - 1))$ after, exact at both $s = 0$
    /// and $s = 1$.
    fn interpolate(&self, goal: &Self, fraction: T) -> Self {
        if fraction == T::zero() {
            return *self;
        }
        if fraction == T::one() {
            return *goal;
        }
        let delta = goal.boxminus(self);
        if fraction <= constant::<T>(0.5) {
            self.boxplus(&(delta * fraction))
        } else {
            goal.boxplus(&(delta * (fraction - T::one())))
        }
    }
}

/// $SO(3)$ as unit quaternions via [`estimate::manifold::so3::So3`], for either [`Right`]
/// (body-frame) or [`Left`] (world-frame) perturbations.
///
/// ```math
/// \begin{aligned}
/// \text{right (body):}\quad & q \boxminus q_0 = \operatorname{Log}(q_0^{-1} \otimes q),
///   & q_0 \boxplus \phi &= q_0 \otimes \operatorname{Exp}(\phi) \\
/// \text{left (world):}\quad & q \boxminus q_0 = \operatorname{Log}(q \otimes q_0^{-1}),
///   & q_0 \boxplus \phi &= \operatorname{Exp}(\phi) \otimes q_0
/// \end{aligned}
/// ```
///
/// The logarithm takes the shorter way, $\lVert \phi \rVert \le \pi$, so $q$ and $-q$, the same
/// rotation, have the same difference from any base.
impl<T: RealField + Copy, P: Perturbation> Configuration for So3<T, P> {
    fn is_finite(&self) -> bool {
        self.unit_quaternion().coords.iter().all(ComplexField::is_finite)
    }

    fn origin() -> Self {
        Self::identity()
    }

    /// Unit length to within $\sqrt{\epsilon}$,
    /// $\left| \lVert q \rVert - 1 \right| \le \sqrt{\epsilon}$. A quaternion that is not unit
    /// length scales every vector it rotates; the tolerance allows the drift of a long chain of
    /// products.
    fn is_valid(&self) -> bool {
        (self.unit_quaternion().coords.norm() - T::one()).abs() <= T::default_epsilon().sqrt()
    }

    /// Slerp from the nearer end: $q_0 \boxplus (\phi s)$ for $s \le \tfrac{1}{2}$ and
    /// $q_{\text{end}} \boxplus (\phi (s - 1))$ after, with $\phi = q_f \boxminus q_0$.
    /// $q_{\text{end}}$ is $q_f$, or $-q_f$ if that lies on the continuous hemisphere, so the
    /// result is exact at both ends ($q_0$ at $s = 0$, $\pm q_f$ at $s = 1$) and never flips
    /// quaternion sign across $s = \tfrac{1}{2}$ (even at an exact half turn).
    fn interpolate(&self, goal: &Self, fraction: T) -> Self {
        if fraction == T::zero() {
            return *self;
        }
        let delta = goal.boxminus(self);
        if fraction <= constant::<T>(0.5) {
            return self.boxplus(&(delta * fraction));
        }
        let dot = self.unit_quaternion().coords.dot(&goal.unit_quaternion().coords);
        let flip = if dot == T::zero() {
            // Exact half turn: break the sign tie with the geodesic midpoint, whose dot product
            // with the aligned endpoint is cos(pi/4) > 0.
            let midpoint = self.boxplus(&(delta * constant::<T>(0.5)));
            midpoint.unit_quaternion().coords.dot(&goal.unit_quaternion().coords) < T::zero()
        } else {
            dot < T::zero()
        };
        let end = if flip {
            Self::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::from_vector(
                -goal.unit_quaternion().coords,
            )))
        } else {
            *goal
        };
        if fraction == T::one() {
            end
        } else {
            end.boxplus(&(delta * (fraction - T::one())))
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::manifold::Manifold;
    use estimate::manifold::so2::So2;
    use estimate::manifold::so3::{Left, Perturbation, Right, So3};
    use nalgebra::{Complex, Quaternion, UnitComplex, UnitQuaternion, Vector2, Vector3};

    use super::Configuration;

    fn negated<P: Perturbation>(orientation: So3<f64, P>) -> So3<f64, P> {
        So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::from_vector(
            -orientation.unit_quaternion().coords,
        )))
    }

    #[test]
    fn vectors_subtract_and_add() {
        let start = Vector2::new(1.0, -2.0);
        let goal = Vector2::new(-3.0, 5.0);
        assert_eq!(goal.boxminus(&start), Vector2::new(-4.0, 7.0));
        assert_eq!(start.boxplus(&goal.boxminus(&start)), goal);
        assert_eq!(start.interpolate(&goal, 0.0), start);
        assert_eq!(start.interpolate(&goal, 1.0), goal);
        assert!(start.is_valid());
    }

    #[test]
    fn so2_interpolates_the_short_way_and_checks_unit_norm() {
        assert_eq!(So2::<f64>::origin(), So2::identity());
        let start = So2::from_radians(PI - 0.2);
        let goal = So2::from_radians(-PI + 0.2);
        assert_eq!(start.interpolate(&goal, 0.0), start);
        assert_eq!(start.interpolate(&goal, 1.0), goal);
        let middle = start.interpolate(&goal, 0.5);
        assert!((middle.radians().abs() - PI).abs() < 1e-12);
        let past_middle = start.interpolate(&goal, 0.75);
        assert!((past_middle.boxminus(&start).x - 0.3).abs() < 1e-12);
        assert!(So2::<f32>::identity().is_valid());
        let stretched = So2::from_unit_complex(UnitComplex::new_unchecked(Complex::new(2.0, 0.0)));
        assert!(!stretched.is_valid());
        let corrupt = So2::from_unit_complex(UnitComplex::new_unchecked(Complex::new(f64::NAN, 0.0)));
        assert!(!corrupt.is_finite());
    }

    #[test]
    fn default_interpolate_uses_boxminus_and_boxplus() {
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct ScalarConfig(f64);

        impl Manifold for ScalarConfig {
            type Scalar = f64;
            type Dim = nalgebra::U1;

            fn boxplus(&self, delta: &nalgebra::Vector1<f64>) -> Self {
                Self(self.0 + delta.x)
            }

            fn boxminus(&self, base: &Self) -> nalgebra::Vector1<f64> {
                nalgebra::Vector1::new(self.0 - base.0)
            }
        }

        impl Configuration for ScalarConfig {
            fn is_finite(&self) -> bool {
                self.0.is_finite()
            }

            fn origin() -> Self {
                Self(0.0)
            }
        }

        assert_eq!(
            ScalarConfig(2.0).interpolate(&ScalarConfig(6.0), 0.25),
            ScalarConfig(3.0)
        );
        assert!(ScalarConfig(0.0).is_valid());
    }

    #[test]
    fn rotations_take_the_short_way_from_either_sign() {
        let start: So3<f64, Right> = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3));
        let goal: So3<f64, Right> = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(-0.4, 0.5, 2.9));
        let rotation = goal.boxminus(&start);
        assert!(rotation.norm() <= PI);
        assert!((negated(goal).boxminus(&start) - rotation).norm() < 1e-14);
        assert!(
            start
                .boxplus(&rotation)
                .unit_quaternion()
                .angle_to(goal.unit_quaternion())
                < 1e-14
        );
    }

    #[test]
    fn rotation_interpolation_is_exact_at_both_ends_and_continuous_for_both_sides() {
        fn check<P: Perturbation>(start: So3<f64, P>, goal: So3<f64, P>) {
            for goal in [goal, negated(goal)] {
                assert_eq!(start.interpolate(&goal, 0.0), start);
                let end = start.interpolate(&goal, 1.0);
                assert!(end == goal || end == negated(goal));
                let before = start.interpolate(&goal, 0.5);
                let after = start.interpolate(&goal, 0.5 + 1e-12);
                assert!((before.unit_quaternion().coords - after.unit_quaternion().coords).norm() < 1e-9);
            }
        }

        let start_q = UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3);
        let goal_q = UnitQuaternion::from_euler_angles(-0.4, 0.5, 2.9);

        check(
            So3::<f64, Right>::from_unit_quaternion(start_q),
            So3::<f64, Right>::from_unit_quaternion(goal_q),
        );
        check(
            So3::<f64, Left>::from_unit_quaternion(start_q),
            So3::<f64, Left>::from_unit_quaternion(goal_q),
        );

        // Exact half turn with negative leading axis component (w = 0): no sign flip across s = 0.5.
        let half_turn_neg = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
            0.0, 0.0, -1.0, 0.0,
        )));
        let identity = So3::<f64, Right>::identity();
        let before = identity.interpolate(&half_turn_neg, 0.5);
        let after = identity.interpolate(&half_turn_neg, 0.5 + 1e-12);
        assert!((before.unit_quaternion().coords - after.unit_quaternion().coords).norm() < 1e-9);
        assert!(
            identity
                .interpolate(&half_turn_neg, 1.0)
                .unit_quaternion()
                .coords
                .dot(&before.unit_quaternion().coords)
                > 0.0
        );
        // Same check for Left perturbation.
        let left_half = So3::<f64, Left>::from_unit_quaternion(*half_turn_neg.unit_quaternion());
        let left_id = So3::<f64, Left>::identity();
        let before = left_id.interpolate(&left_half, 0.5);
        let after = left_id.interpolate(&left_half, 0.5 + 1e-12);
        assert!((before.unit_quaternion().coords - after.unit_quaternion().coords).norm() < 1e-9);
    }

    #[test]
    fn unit_norm_is_checked() {
        assert!(So3::<f32, Right>::identity().is_valid());
        let stretched = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
            1.01, 0.0, 0.0, 0.0,
        )));
        assert!(!stretched.is_valid());
        let nan = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
            f64::NAN,
            0.0,
            0.0,
            0.0,
        )));
        assert!(!nan.is_valid());
        let inf = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
            f64::INFINITY,
            0.0,
            0.0,
            0.0,
        )));
        assert!(!inf.is_finite());
        let _ = Vector3::<f64>::origin();
    }
}
