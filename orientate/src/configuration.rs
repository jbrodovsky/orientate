//! The [`Configuration`] trait: the space the core's waypoints, segments and missions move in.
//!
//! A configuration is a point $q$ in a space $\mathcal{M}$ whose tangent space is
//! $\mathbb{R}^n$. Two operations connect them, with the same meaning and argument order as
//! `estimate`'s `Manifold`:
//!
//! ```math
//! q \boxminus q_0 \in \mathbb{R}^n \quad \text{(difference)}, \qquad
//! q_0 \boxplus \delta \in \mathcal{M} \quad \text{(retract)}
//! ```
//!
//! For a vector space they are plain subtraction and addition. For rotations they are the
//! logarithm and exponential maps. Everything the core does with configurations goes through
//! them: a straight segment is $q(t) = q_0 \boxplus (\Delta s(t))$ with
//! $\Delta = q_f \boxminus q_0$, and a waypoint is reached when
//! $\lVert q \boxminus q_i \rVert \le R$.
//!
//! Implementations are provided for `SVector<T, N>` (positions, joint angles) and
//! `UnitQuaternion<T>` (orientation). Implement the trait for your own space to use the core
//! with it.
//!
//! # Examples
//!
//! The same operations on a vector and on a rotation:
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use nalgebra::{UnitQuaternion, Vector2, Vector3};
//! use orientate::Configuration;
//!
//! let start = Vector2::new(1.0, 2.0);
//! let goal = Vector2::new(4.0, 6.0);
//! assert_eq!(goal.difference(&start), Vector2::new(3.0, 4.0));
//! assert_eq!(start.retract(&Vector2::new(3.0, 4.0)), goal);
//!
//! let level = UnitQuaternion::identity();
//! let yawed = UnitQuaternion::from_euler_angles(0.0, 0.0, FRAC_PI_2);
//! let rotation = yawed.difference(&level);
//! assert!((rotation - Vector3::z() * FRAC_PI_2).norm() < 1e-15);
//! assert!(level.retract(&rotation).angle_to(&yawed) < 1e-15);
//! ```

use core::fmt::Debug;

use nalgebra::{ComplexField, Quaternion, RealField, SVector, UnitQuaternion, Vector3};

use crate::time_scaling::constant;

/// A point in a space with a vector tangent space: what the core's types move through.
///
/// `difference` and `retract` are inverses near a point,
/// $q_0 \boxplus (q \boxminus q_0) = q$, and the core relies on nothing else. Their meaning
/// and argument order match `estimate`'s `Manifold` (`boxminus`, `boxplus`), so one type can
/// implement both by forwarding.
///
/// # For implementors
///
/// - The tangent is an `SVector<Self::Scalar, DOF>`, the only type that implements
///   [`Tangent`].
/// - `difference` and `retract` never panic. For finite inputs they may still overflow; the
///   core checks every result it uses and reports a non-finite one as an error.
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
/// use nalgebra::Vector1;
/// use orientate::{Configuration, GuidanceError, Waypoint};
///
/// #[derive(Debug, Clone, Copy, PartialEq)]
/// struct Angle(f64);
///
/// fn wrap(angle: f64) -> f64 {
///     PI - (PI - angle).rem_euclid(2.0 * PI)
/// }
///
/// impl Configuration for Angle {
///     type Scalar = f64;
///     type Tangent = Vector1<f64>;
///
///     fn difference(&self, base: &Self) -> Vector1<f64> {
///         Vector1::new(wrap(self.0 - base.0))
///     }
///
///     fn retract(&self, tangent: &Vector1<f64>) -> Self {
///         Self(wrap(self.0 + tangent.x))
///     }
///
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
pub trait Configuration: Copy + PartialEq + Debug {
    /// The scalar of the tangent space, `f32` or `f64`.
    type Scalar: RealField + Copy;

    /// The tangent vector, an `SVector<Self::Scalar, DOF>`.
    ///
    /// DOF is the space's number of degrees of freedom $n$.
    type Tangent: Tangent<Self::Scalar>;

    /// The difference $q \boxminus q_0$: the tangent vector at `base` that leads to `self`.
    ///
    /// ```math
    /// \boxminus : \mathcal{M} \times \mathcal{M} \to \mathbb{R}^n
    /// ```
    ///
    /// # Arguments
    ///
    /// * `base` - The configuration $q_0$ the tangent vector starts from.
    ///
    /// # Returns
    ///
    /// The tangent vector $q \boxminus q_0$, where $q$ is `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use orientate::Configuration;
    ///
    /// let configuration = Vector3::new(1.0, 2.0, 3.0);
    /// assert_eq!(configuration.difference(&Vector3::new(1.0, 1.0, 1.0)), Vector3::new(0.0, 1.0, 2.0));
    /// ```
    fn difference(&self, base: &Self) -> Self::Tangent;

    /// The retraction $q_0 \boxplus \delta$: move from `self` along `tangent`.
    ///
    /// ```math
    /// \boxplus : \mathcal{M} \times \mathbb{R}^n \to \mathcal{M}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `tangent` - The tangent vector $\delta$, at `self`.
    ///
    /// # Returns
    ///
    /// The configuration $q_0 \boxplus \delta$, where $q_0$ is `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::Configuration;
    ///
    /// let turned = UnitQuaternion::identity().retract(&Vector3::new(0.0, 0.0, PI));
    /// assert!((turned.angle() - PI).abs() < 1e-15);
    /// ```
    #[must_use]
    fn retract(&self, tangent: &Self::Tangent) -> Self;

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
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::Configuration;
    ///
    /// assert_eq!(<Vector3<f64> as Configuration>::origin(), Vector3::zeros());
    /// assert_eq!(<UnitQuaternion<f32> as Configuration>::origin(), UnitQuaternion::identity());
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
    /// `true` if the configuration satisfies the constraint: for a unit quaternion, a norm
    /// within $\sqrt{\epsilon}$ of 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{Quaternion, UnitQuaternion};
    /// use orientate::Configuration;
    ///
    /// assert!(UnitQuaternion::<f64>::identity().is_valid());
    /// assert!(!UnitQuaternion::new_unchecked(Quaternion::new(2.0, 0.0, 0.0, 0.0)).is_valid());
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
    /// Override it to make the ends exact: the provided version returns $q_0$ exactly at
    /// $s = 0$, but at $s = 1$ only $q_f$ to rounding. Both provided implementations are exact
    /// at both ends.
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
        self.retract(&goal.difference(self).scale(fraction))
    }
}

/// A tangent vector of a [`Configuration`]: implemented only for `SVector<T, N>`.
///
/// The trait is sealed, and its operations are private to this crate. Name an `SVector` as
/// [`Configuration::Tangent`] and use nalgebra's own methods on it.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::configuration::Tangent;
///
/// fn degrees_of_freedom<V: Tangent<f64>>(_tangent: &V) -> &'static str {
///     "any SVector"
/// }
/// assert_eq!(degrees_of_freedom(&Vector3::<f64>::zeros()), "any SVector");
/// ```
pub trait Tangent<T: RealField + Copy>: sealed::TangentOperations<T> {}

impl<T: RealField + Copy, const N: usize> Tangent<T> for SVector<T, N> {}

/// The operations the core needs on a tangent vector, sealed so that only `SVector` has them.
mod sealed {
    use core::fmt::Debug;

    use nalgebra::{ComplexField, RealField, SVector};

    /// Tangent-vector operations, forwarded to nalgebra.
    pub trait TangentOperations<T: RealField + Copy>: Copy + PartialEq + Debug {
        /// The zero vector.
        fn zeros() -> Self;
        /// $\delta \, k$.
        fn scale(&self, factor: T) -> Self;
        /// $\delta / k$.
        fn unscale(&self, divisor: T) -> Self;
        /// $\delta_a \cdot \delta_b$.
        fn dot(&self, other: &Self) -> T;
        /// $\lVert \delta \rVert_2$.
        fn norm(&self) -> T;
        /// $\lVert \delta \rVert_\infty$.
        fn amax(&self) -> T;
        /// Whether every component is finite.
        fn is_finite(&self) -> bool;
        /// The components, in order.
        fn components(&self) -> &[T];
    }

    impl<T: RealField + Copy, const N: usize> TangentOperations<T> for SVector<T, N> {
        fn zeros() -> Self {
            Self::zeros()
        }

        fn scale(&self, factor: T) -> Self {
            Self::scale(self, factor)
        }

        fn unscale(&self, divisor: T) -> Self {
            Self::unscale(self, divisor)
        }

        fn dot(&self, other: &Self) -> T {
            Self::dot(self, other)
        }

        fn norm(&self) -> T {
            Self::norm(self)
        }

        fn amax(&self) -> T {
            Self::amax(self)
        }

        fn is_finite(&self) -> bool {
            self.iter().all(ComplexField::is_finite)
        }

        fn components(&self) -> &[T] {
            self.as_slice()
        }
    }
}

pub(crate) use sealed::TangentOperations;

/// $\mathbb{R}^N$: difference and retraction are subtraction and addition.
impl<T: RealField + Copy, const N: usize> Configuration for SVector<T, N> {
    type Scalar = T;
    type Tangent = Self;

    fn difference(&self, base: &Self) -> Self {
        self - base
    }

    fn retract(&self, tangent: &Self) -> Self {
        self + tangent
    }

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

/// $SO(3)$ as unit quaternions, perturbed on the right (in the body frame).
///
/// ```math
/// q \boxminus q_0 = \operatorname{Log}(q_0^{-1} \otimes q), \qquad
/// q_0 \boxplus \phi = q_0 \otimes \operatorname{Exp}(\phi)
/// ```
///
/// The logarithm takes the shorter way, $\lVert \phi \rVert \le \pi$, so $q$ and $-q$, the same
/// rotation, have the same difference from any base. A tangent vector is a rotation vector in
/// the body frame of $q_0$: the axis times the angle, in radians.
impl<T: RealField + Copy> Configuration for UnitQuaternion<T> {
    type Scalar = T;
    type Tangent = Vector3<T>;

    fn difference(&self, base: &Self) -> Vector3<T> {
        (base.inverse() * self).scaled_axis()
    }

    fn retract(&self, tangent: &Vector3<T>) -> Self {
        self * Self::from_scaled_axis(*tangent)
    }

    fn is_finite(&self) -> bool {
        self.coords.iter().all(ComplexField::is_finite)
    }

    fn origin() -> Self {
        Self::identity()
    }

    /// Unit length to within $\sqrt{\epsilon}$,
    /// $\left| \lVert q \rVert - 1 \right| \le \sqrt{\epsilon}$. A quaternion that is not unit
    /// length scales every vector it rotates; the tolerance allows the drift of a long chain of
    /// products.
    fn is_valid(&self) -> bool {
        (self.coords.norm() - T::one()).abs() <= T::default_epsilon().sqrt()
    }

    /// Slerp from the nearer end: $q_0 \otimes \operatorname{Exp}(\phi s)$ for
    /// $s \le \tfrac{1}{2}$ and $q_{\text{end}} \otimes \operatorname{Exp}(\phi (s - 1))$ after,
    /// with $\phi = q_f \boxminus q_0$. $q_{\text{end}}$ is $q_f$, or $-q_f$ if that is on the
    /// near hemisphere, so the result is exactly $q_0$ at $s = 0$, exactly $\pm q_f$ at $s = 1$,
    /// and continuous in between.
    fn interpolate(&self, goal: &Self, fraction: T) -> Self {
        let relative = self.inverse() * goal;
        let rotation = relative.scaled_axis();
        if fraction <= constant::<T>(0.5) {
            self * Self::from_scaled_axis(rotation * fraction)
        } else {
            let end = if relative.scalar() < T::zero() {
                Self::new_unchecked(Quaternion::from_vector(-goal.coords))
            } else {
                *goal
            };
            end * Self::from_scaled_axis(rotation * (fraction - T::one()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Configuration, TangentOperations};
    use core::f64::consts::PI;
    use nalgebra::{Quaternion, UnitQuaternion, Vector2, Vector3};

    fn negated(orientation: UnitQuaternion<f64>) -> UnitQuaternion<f64> {
        UnitQuaternion::new_unchecked(Quaternion::from_vector(-orientation.coords))
    }

    #[test]
    fn vectors_subtract_and_add() {
        let start = Vector2::new(1.0, -2.0);
        let goal = Vector2::new(-3.0, 5.0);
        assert_eq!(goal.difference(&start), Vector2::new(-4.0, 7.0));
        assert_eq!(start.retract(&goal.difference(&start)), goal);
        assert_eq!(start.interpolate(&goal, 0.0), start);
        assert_eq!(start.interpolate(&goal, 1.0), goal);
        assert!(start.is_valid());
    }

    #[test]
    fn rotations_take_the_short_way_from_either_sign() {
        let start = UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3);
        let goal = UnitQuaternion::from_euler_angles(-0.4, 0.5, 2.9);
        let rotation = goal.difference(&start);
        assert!(rotation.norm() <= PI);
        assert!((negated(goal).difference(&start) - rotation).norm() < 1e-14);
        assert!(start.retract(&rotation).angle_to(&goal) < 1e-14);
    }

    #[test]
    fn rotation_interpolation_is_exact_at_both_ends_and_continuous() {
        let start = UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3);
        let goal = UnitQuaternion::from_euler_angles(-0.4, 0.5, 2.9);
        for goal in [goal, negated(goal)] {
            assert_eq!(start.interpolate(&goal, 0.0), start);
            let end = start.interpolate(&goal, 1.0);
            assert!(end == goal || end == negated(goal));
            let before = start.interpolate(&goal, 0.5);
            let after = start.interpolate(&goal, 0.5 + 1e-12);
            assert!((before.coords - after.coords).norm() < 1e-9);
        }
    }

    #[test]
    fn unit_norm_is_checked() {
        assert!(UnitQuaternion::<f32>::identity().is_valid());
        assert!(!UnitQuaternion::new_unchecked(Quaternion::new(1.01, 0.0, 0.0, 0.0)).is_valid());
        assert!(!UnitQuaternion::new_unchecked(Quaternion::new(f64::NAN, 0.0, 0.0, 0.0)).is_valid());
        assert!(!UnitQuaternion::new_unchecked(Quaternion::new(f64::INFINITY, 0.0, 0.0, 0.0)).is_finite());
    }

    #[test]
    fn tangent_operations_forward_to_nalgebra() {
        let tangent = Vector3::new(3.0, -4.0, 0.0);
        assert_eq!(TangentOperations::norm(&tangent), 5.0);
        assert_eq!(TangentOperations::amax(&tangent), 4.0);
        assert_eq!(TangentOperations::components(&tangent), &[3.0, -4.0, 0.0]);
        assert!(!TangentOperations::is_finite(&Vector3::new(0.0, f64::NAN, 0.0)));
    }
}
