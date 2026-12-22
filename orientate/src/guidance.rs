//! The `Guidance` trait and the shared [`Setpoint`].
//!
//! A guidance law reads a state and a time step and returns a setpoint, one step at a time:
//!
//! ```math
//! s_k = g\left( x_k, \Delta t_k \right)
//! ```
//!
//! where $x_k$ is whatever state the law reads,
//! $\Delta t_k > 0$ is the time step and $s_k$ is the setpoint a controller tracks. Laws in the
//! core work in any [`Configuration`] and return [`Setpoint`]; a law with a different output
//! defines its own setpoint type.
//!
//! # Examples
//!
//! A law that holds a fixed configuration:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{Guidance, GuidanceError, Setpoint};
//!
//! struct Hold {
//!     configuration: Vector2<f64>,
//! }
//!
//! impl Guidance for Hold {
//!     type Scalar = f64;
//!     type State = Vector2<f64>;
//!     type Setpoint = Setpoint<Vector2<f64>>;
//!
//!     fn update(&mut self, state: &Vector2<f64>, time_step: f64) -> Result<Setpoint<Vector2<f64>>, GuidanceError> {
//!         if !time_step.is_finite() || !state.iter().all(|component| component.is_finite()) {
//!             return Err(GuidanceError::NonFinite);
//!         }
//!         if time_step <= 0.0 {
//!             return Err(GuidanceError::InvalidParameter);
//!         }
//!         Ok(Setpoint::hold(self.configuration))
//!     }
//!
//!     fn reset(&mut self) {}
//! }
//!
//! let mut law = Hold { configuration: Vector2::new(1.0, 2.0) };
//! let setpoint = law.update(&Vector2::zeros(), 0.01)?;
//! assert_eq!(setpoint.position, Vector2::new(1.0, 2.0));
//! assert_eq!(law.update(&Vector2::zeros(), 0.0), Err(GuidanceError::InvalidParameter));
//! assert_eq!(law.update(&Vector2::zeros(), f64::NAN), Err(GuidanceError::NonFinite));
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{ComplexField, DefaultAllocator, Owned, RealField};

use crate::GuidanceError;
use crate::configuration::{Configuration, Tangent};

/// A discrete-time guidance law: state and time step in, setpoint out.
///
/// Dispatch is static: write `fn run<G: Guidance>(law: &mut G)`, never `dyn Guidance`.
///
/// # For implementors
///
/// - Return [`GuidanceError::NonFinite`] for a NaN or $\pm\infty$ in the state or the time
///   step, and [`GuidanceError::InvalidParameter`] for a finite time step that is not $> 0$.
/// - A call that returns `Err` leaves the law's state bit-identical (see [`crate::error`]).
/// - Every returned setpoint is finite and within the law's configured limits.
///
/// # Examples
///
/// A law that steps toward a goal at a fixed speed $v$, commanding
/// $q_{k+1} = q_k + \min(v \Delta t, \lVert e \rVert) \hat{e}$ with $e = q_{\text{goal}} - q_k$:
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::{Guidance, GuidanceError, Setpoint};
///
/// struct StepToward {
///     goal: Vector3<f64>,
///     speed: f64,
/// }
///
/// impl Guidance for StepToward {
///     type Scalar = f64;
///     type State = Vector3<f64>;
///     type Setpoint = Setpoint<Vector3<f64>>;
///
///     fn update(&mut self, configuration: &Vector3<f64>, time_step: f64) -> Result<Setpoint<Vector3<f64>>, GuidanceError> {
///         if !time_step.is_finite() {
///             return Err(GuidanceError::NonFinite);
///         }
///         if time_step <= 0.0 {
///             return Err(GuidanceError::InvalidParameter);
///         }
///         let error = self.goal - configuration;
///         let distance = error.norm();
///         if !distance.is_finite() {
///             return Err(GuidanceError::NonFinite);
///         }
///         let step = (self.speed * time_step).min(distance);
///         let direction = if distance > 0.0 { error / distance } else { Vector3::zeros() };
///         Ok(Setpoint::new(configuration + direction * step, direction * self.speed, Vector3::zeros()))
///     }
///
///     fn reset(&mut self) {}
/// }
///
/// let mut law = StepToward { goal: Vector3::new(10.0, 0.0, 0.0), speed: 2.0 };
/// let setpoint = law.update(&Vector3::zeros(), 0.5)?;
/// assert_eq!(setpoint.position, Vector3::new(1.0, 0.0, 0.0));
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait Guidance {
    /// The real scalar, `f32` or `f64`.
    type Scalar: RealField + Copy;
    /// What the law reads each step. The trait puts no constraint on it.
    type State;
    /// What the law commands: [`Setpoint`] for configuration-space laws.
    type Setpoint;

    /// Computes the setpoint for one step.
    ///
    /// # Arguments
    ///
    /// * `state` - The current state $x_k$.
    /// * `time_step` - The time since the previous update, $\Delta t_k > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// The setpoint $s_k$, finite and within the law's limits.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the state or `time_step` contains a NaN or $\pm\infty$,
    /// [`GuidanceError::InvalidParameter`] if `time_step` is finite and not $> 0$, and any
    /// law-specific error. On `Err` the law's state is unchanged.
    ///
    /// # Examples
    ///
    /// See the [trait-level example](Guidance).
    ///
    /// ```
    /// # use nalgebra::Vector1;
    /// # use orientate::{Guidance, GuidanceError, Setpoint};
    /// # struct Origin;
    /// # impl Guidance for Origin {
    /// #     type Scalar = f64;
    /// #     type State = Vector1<f64>;
    /// #     type Setpoint = Setpoint<Vector1<f64>>;
    /// #     fn update(&mut self, _: &Vector1<f64>, _: f64) -> Result<Setpoint<Vector1<f64>>, GuidanceError> {
    /// #         Ok(Setpoint::hold(Vector1::zeros()))
    /// #     }
    /// #     fn reset(&mut self) {}
    /// # }
    /// let setpoint = Origin.update(&Vector1::new(3.0), 0.1)?;
    /// assert_eq!(setpoint.position, Vector1::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn update(&mut self, state: &Self::State, time_step: Self::Scalar) -> Result<Self::Setpoint, GuidanceError>;

    /// Returns the law to its initial state, keeping its configuration.
    ///
    /// Clears integrators, timers and the active waypoint.
    ///
    /// # Examples
    ///
    /// ```
    /// # use nalgebra::Vector1;
    /// # use orientate::{Guidance, GuidanceError, Setpoint};
    /// struct Counter { steps: u32 }
    /// # impl Guidance for Counter {
    /// #     type Scalar = f64;
    /// #     type State = Vector1<f64>;
    /// #     type Setpoint = Setpoint<Vector1<f64>>;
    /// #     fn update(&mut self, state: &Vector1<f64>, _: f64) -> Result<Setpoint<Vector1<f64>>, GuidanceError> {
    /// #         self.steps += 1;
    /// #         Ok(Setpoint::hold(*state))
    /// #     }
    /// #     fn reset(&mut self) { self.steps = 0; }
    /// # }
    /// let mut law = Counter { steps: 0 };
    /// law.update(&Vector1::zeros(), 0.1)?;
    /// law.reset();
    /// assert_eq!(law.steps, 0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn reset(&mut self);
}

/// A setpoint in any [`Configuration`]: position, with velocity and acceleration feedforward.
///
/// The common output of every core law. The velocity $\dot{q}_d$ and acceleration
/// $\ddot{q}_d$ are tangent vectors at the position $q_d$, in the units of the configuration
/// (meters for a position, radians for a revolute joint) per second and per second squared. A
/// tracking controller uses `position` as its reference and the other two as feedforward.
///
/// For an orientation, `Setpoint<So3<T, Right>>`, the position is a 3-D rotation from body frame
/// to fixed frame, and the velocity and acceleration are the angular velocity $\omega_d$ and
/// angular acceleration $\dot{\omega}_d$ in the body frame, as a rate gyro measures them. For
/// the fixed frame, rotate them by the orientation:
/// `setpoint.position.unit_quaternion() * setpoint.velocity` (or use `So3<T, Left>` directly for
/// world-frame rates). An attitude controller can feed forward
/// $\tau = J \dot{\omega}_d + \omega_d \times J \omega_d$.
///
/// Plain data with public fields: a law guarantees its setpoints are finite, and
/// [`Setpoint::is_finite`] checks one built by hand, or one read with the `serde` feature. A
/// finite position read with the `serde` feature must also pass
/// [`Configuration::is_valid`]: a configuration breaking its representation constraint is an
/// error rather than silently repaired, as a segment's constructor rejects one.
///
/// # Examples
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::{Vector2, Vector3};
/// use orientate::Setpoint;
///
/// let setpoint = Setpoint::new(Vector2::new(1.0, 0.0), Vector2::new(0.5, 0.0), Vector2::zeros());
/// assert_eq!(setpoint.velocity.x, 0.5);
/// assert!(setpoint.is_finite());
///
/// // Yawed 90°, turning about the body z axis at 0.1 rad/s.
/// let orientation: So3<f64, Right> = So3::from_axis_radians(&Vector3::z_axis(), FRAC_PI_2);
/// let turning = Setpoint::new(orientation, Vector3::new(0.0, 0.0, 0.1), Vector3::zeros());
/// // The body z axis is the fixed z axis here, so both frames agree.
/// assert!((turning.position.unit_quaternion() * turning.velocity - Vector3::new(0.0, 0.0, 0.1)).norm() < 1e-15);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(serialize = "C: serde::Serialize, Tangent<C>: serde::Serialize"))
)]
pub struct Setpoint<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    /// The reference configuration $q_d$.
    pub position: C,
    /// The velocity feedforward $\dot{q}_d$, a tangent vector at $q_d$.
    pub velocity: Tangent<C>,
    /// The acceleration feedforward $\ddot{q}_d$, a tangent vector at $q_d$.
    pub acceleration: Tangent<C>,
}

impl<C: Configuration> Copy for Setpoint<C>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Owned<C::Scalar, C::Dim>: Copy,
{
}

impl<C: Configuration> Setpoint<C>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Creates a setpoint from its three components.
    ///
    /// # Arguments
    ///
    /// * `position` - The reference configuration $q_d$.
    /// * `velocity` - The velocity feedforward $\dot{q}_d$.
    /// * `acceleration` - The acceleration feedforward $\ddot{q}_d$.
    ///
    /// # Returns
    ///
    /// The setpoint, unchecked. Use [`Setpoint::is_finite`] if the inputs are untrusted.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::Setpoint;
    ///
    /// let setpoint = Setpoint::new(Vector1::new(1.0), Vector1::new(2.0), Vector1::new(3.0));
    /// assert_eq!(setpoint.acceleration.x, 3.0);
    /// ```
    pub const fn new(position: C, velocity: Tangent<C>, acceleration: Tangent<C>) -> Self {
        Self {
            position,
            velocity,
            acceleration,
        }
    }

    /// Creates a setpoint that holds `position` at rest.
    ///
    /// # Arguments
    ///
    /// * `position` - The configuration to hold, $q_d$, with $\dot{q}_d = \ddot{q}_d = 0$.
    ///
    /// # Returns
    ///
    /// The setpoint with zero velocity and acceleration.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::{Vector2, Vector3};
    /// use orientate::Setpoint;
    ///
    /// let setpoint = Setpoint::hold(Vector2::new(1.0_f32, 2.0));
    /// assert_eq!(setpoint.velocity, Vector2::zeros());
    /// let level = Setpoint::hold(So3::<f64, Right>::identity());
    /// assert_eq!(level.velocity, Vector3::zeros());
    /// ```
    pub fn hold(position: C) -> Self {
        Self::new(position, Tangent::<C>::zeros(), Tangent::<C>::zeros())
    }

    /// Checks that every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component of the position, velocity or acceleration is a NaN or
    /// $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::{Quaternion, UnitQuaternion, Vector1};
    /// use orientate::Setpoint;
    ///
    /// assert!(Setpoint::hold(Vector1::new(1.0)).is_finite());
    /// assert!(!Setpoint::hold(Vector1::new(f64::NAN)).is_finite());
    /// let corrupt = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
    ///     f64::NAN,
    ///     0.0,
    ///     0.0,
    ///     0.0,
    /// )));
    /// assert!(!Setpoint::hold(corrupt).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.position.is_finite()
            && self.velocity.iter().all(ComplexField::is_finite)
            && self.acceleration.iter().all(ComplexField::is_finite)
    }
}

/// Reads a setpoint field by field, then rejects a finite position that fails
/// [`Configuration::is_valid`].
#[cfg(feature = "serde")]
impl<'de, C> serde::Deserialize<'de> for Setpoint<C>
where
    C: Configuration + serde::Deserialize<'de>,
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Tangent<C>: serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = SetpointFields::<C>::deserialize(deserializer)?;
        if fields.position.is_finite() && !fields.position.is_valid() {
            return Err(serde::de::Error::custom(GuidanceError::InvalidParameter));
        }
        Ok(Self::new(fields.position, fields.velocity, fields.acceleration))
    }
}

/// The wire form of a [`Setpoint`], before its position is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields, rename = "Setpoint")]
#[serde(bound(deserialize = "C: serde::Deserialize<'de>, Tangent<C>: serde::Deserialize<'de>"))]
struct SetpointFields<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    position: C,
    velocity: Tangent<C>,
    acceleration: Tangent<C>,
}

#[cfg(test)]
mod tests {
    use super::Setpoint;
    use nalgebra::{Vector2, Vector6};

    #[test]
    fn hold_is_at_rest() {
        let setpoint = Setpoint::hold(Vector6::repeat(0.5_f32));
        assert_eq!(setpoint.position, Vector6::repeat(0.5));
        assert_eq!(setpoint.velocity, Vector6::zeros());
        assert_eq!(setpoint.acceleration, Vector6::zeros());
    }

    #[test]
    fn non_finite_in_any_component_is_detected() {
        let finite = Setpoint::new(Vector2::new(1.0, 2.0), Vector2::zeros(), Vector2::zeros());
        assert!(finite.is_finite());
        for component in 0..3 {
            let mut setpoint = finite;
            let vector = match component {
                0 => &mut setpoint.position,
                1 => &mut setpoint.velocity,
                _ => &mut setpoint.acceleration,
            };
            vector.y = f64::INFINITY;
            assert!(!setpoint.is_finite());
        }
    }
}
