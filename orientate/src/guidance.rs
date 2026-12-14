//! The `Guidance` trait and the shared setpoints: configuration space and orientation.
//!
//! A guidance law reads a state and a time step and returns a setpoint, one step at a time:
//!
//! ```math
//! s_k = g\left( x_k, \Delta t_k \right)
//! ```
//!
//! where $x_k$ is whatever state the law reads,
//! $\Delta t_k > 0$ is the time step and $s_k$ is the setpoint a controller tracks. Laws in the
//! core work in an $N$-dimensional configuration space and return [`Setpoint`]; a law with a
//! different output defines its own setpoint type.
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
//!     type Setpoint = Setpoint<f64, 2>;
//!
//!     fn update(&mut self, state: &Vector2<f64>, time_step: f64) -> Result<Setpoint<f64, 2>, GuidanceError> {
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

use nalgebra::{ComplexField, RealField, SVector, UnitQuaternion, Vector3};

use crate::GuidanceError;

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
///     type Setpoint = Setpoint<f64, 3>;
///
///     fn update(&mut self, configuration: &Vector3<f64>, time_step: f64) -> Result<Setpoint<f64, 3>, GuidanceError> {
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
    /// #     type Setpoint = Setpoint<f64, 1>;
    /// #     fn update(&mut self, _: &Vector1<f64>, _: f64) -> Result<Setpoint<f64, 1>, GuidanceError> {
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
    /// #     type Setpoint = Setpoint<f64, 1>;
    /// #     fn update(&mut self, state: &Vector1<f64>, _: f64) -> Result<Setpoint<f64, 1>, GuidanceError> {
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

/// A configuration-space setpoint: position, velocity and acceleration feedforward.
///
/// The common output of every core law, in the units of the configuration (meters for a
/// position, radians for a revolute joint) and their time derivatives. A tracking controller
/// uses `position` as its reference and `velocity` and `acceleration` as feedforward.
///
/// Plain data with public fields: a law guarantees its setpoints are finite, and
/// [`Setpoint::is_finite`] checks one built by hand, or one read with the `serde` feature.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::Setpoint;
///
/// let setpoint = Setpoint::new(Vector2::new(1.0, 0.0), Vector2::new(0.5, 0.0), Vector2::zeros());
/// assert_eq!(setpoint.velocity.x, 0.5);
/// assert!(setpoint.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Setpoint<T: RealField + Copy, const N: usize> {
    /// The reference configuration $q_d$.
    pub position: SVector<T, N>,
    /// The velocity feedforward $\dot{q}_d$.
    pub velocity: SVector<T, N>,
    /// The acceleration feedforward $\ddot{q}_d$.
    pub acceleration: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> Setpoint<T, N> {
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
    pub const fn new(position: SVector<T, N>, velocity: SVector<T, N>, acceleration: SVector<T, N>) -> Self {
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
    /// use nalgebra::Vector2;
    /// use orientate::Setpoint;
    ///
    /// let setpoint = Setpoint::hold(Vector2::new(1.0_f32, 2.0));
    /// assert_eq!(setpoint.velocity, Vector2::zeros());
    /// ```
    pub fn hold(position: SVector<T, N>) -> Self {
        Self::new(position, SVector::zeros(), SVector::zeros())
    }

    /// Checks that every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::Setpoint;
    ///
    /// assert!(Setpoint::hold(Vector1::new(1.0)).is_finite());
    /// assert!(!Setpoint::hold(Vector1::new(f64::NAN)).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        [&self.position, &self.velocity, &self.acceleration]
            .into_iter()
            .all(|vector| vector.iter().all(ComplexField::is_finite))
    }
}

/// An orientation setpoint: attitude, with angular velocity and acceleration feedforward.
///
/// The orientation $q_d$ is a unit quaternion that rotates body-frame vectors into the fixed
/// frame. The angular velocity $\omega_d$ and angular acceleration $\dot{\omega}_d$ are in the
/// body frame, as a rate gyro measures them:
///
/// ```math
/// \dot{q}_d = \tfrac{1}{2} \, q_d \otimes \begin{bmatrix} 0 \\ \omega_d \end{bmatrix}
/// ```
///
/// For the fixed frame, rotate them by the orientation: `setpoint.orientation *
/// setpoint.angular_velocity`. An attitude controller uses `orientation` as its reference and
/// the other two as feedforward, for example $\tau = J \dot{\omega}_d + \omega_d \times J
/// \omega_d$ plus feedback.
///
/// Plain data with public fields, like [`Setpoint`]: a law guarantees its setpoints are finite,
/// and [`OrientationSetpoint::is_finite`] checks one built by hand, or one read with the `serde`
/// feature. On the wire the orientation is the quaternion's $[x, y, z, w]$ coordinates, and it
/// is read like [`UnitQuaternion::from_quaternion`] builds one in code: normalized, and an error
/// if it is zero or not finite, so a misformed quaternion can't scale the vectors it rotates.
///
/// # Examples
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use nalgebra::{UnitQuaternion, Vector3};
/// use orientate::OrientationSetpoint;
///
/// // Yawed 90°, turning about the body z axis at 0.1 rad/s.
/// let orientation = UnitQuaternion::from_euler_angles(0.0, 0.0, FRAC_PI_2);
/// let setpoint = OrientationSetpoint::new(orientation, Vector3::new(0.0, 0.0, 0.1), Vector3::zeros());
/// // The body z axis is the fixed z axis here, so both frames agree.
/// assert!((setpoint.orientation * setpoint.angular_velocity - Vector3::new(0.0, 0.0, 0.1)).norm() < 1e-15);
/// assert!(setpoint.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct OrientationSetpoint<T: RealField + Copy> {
    /// The reference orientation $q_d$, body frame to fixed frame.
    #[cfg_attr(feature = "serde", serde(deserialize_with = "deserialize_unit_quaternion"))]
    pub orientation: UnitQuaternion<T>,
    /// The angular velocity feedforward $\omega_d$, in the body frame.
    pub angular_velocity: Vector3<T>,
    /// The angular acceleration feedforward $\dot{\omega}_d$, in the body frame.
    pub angular_acceleration: Vector3<T>,
}

impl<T: RealField + Copy> OrientationSetpoint<T> {
    /// Creates an orientation setpoint from its three components.
    ///
    /// # Arguments
    ///
    /// * `orientation` - The reference orientation $q_d$, body frame to fixed frame.
    /// * `angular_velocity` - The angular velocity feedforward $\omega_d$, in the body frame.
    /// * `angular_acceleration` - The angular acceleration feedforward $\dot{\omega}_d$, in the
    ///   body frame.
    ///
    /// # Returns
    ///
    /// The setpoint, unchecked. Use [`OrientationSetpoint::is_finite`] if the inputs are
    /// untrusted.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::OrientationSetpoint;
    ///
    /// let setpoint = OrientationSetpoint::new(UnitQuaternion::identity(), Vector3::x(), Vector3::zeros());
    /// assert_eq!(setpoint.angular_velocity, Vector3::new(1.0, 0.0, 0.0));
    /// ```
    pub const fn new(
        orientation: UnitQuaternion<T>,
        angular_velocity: Vector3<T>,
        angular_acceleration: Vector3<T>,
    ) -> Self {
        Self {
            orientation,
            angular_velocity,
            angular_acceleration,
        }
    }

    /// Creates a setpoint that holds `orientation` at rest.
    ///
    /// # Arguments
    ///
    /// * `orientation` - The orientation to hold, $q_d$, with $\omega_d = \dot{\omega}_d = 0$.
    ///
    /// # Returns
    ///
    /// The setpoint with zero angular velocity and acceleration.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::OrientationSetpoint;
    ///
    /// let setpoint = OrientationSetpoint::hold(UnitQuaternion::from_euler_angles(0.1_f32, 0.0, 0.0));
    /// assert_eq!(setpoint.angular_velocity, Vector3::zeros());
    /// ```
    pub fn hold(orientation: UnitQuaternion<T>) -> Self {
        Self::new(orientation, Vector3::zeros(), Vector3::zeros())
    }

    /// Checks that every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component of the quaternion or either vector is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::{Quaternion, UnitQuaternion, Vector3};
    /// use orientate::OrientationSetpoint;
    ///
    /// assert!(OrientationSetpoint::hold(UnitQuaternion::<f64>::identity()).is_finite());
    /// let corrupt = UnitQuaternion::new_unchecked(Quaternion::new(f64::NAN, 0.0, 0.0, 0.0));
    /// assert!(!OrientationSetpoint::hold(corrupt).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.orientation.coords.iter().all(ComplexField::is_finite)
            && [&self.angular_velocity, &self.angular_acceleration]
                .into_iter()
                .all(|vector| vector.iter().all(ComplexField::is_finite))
    }
}

/// Reads a unit quaternion off the wire the way it is built in code: normalized.
///
/// nalgebra's own `Unit` deserializer wraps the value as it is, so a quaternion of norm 2 would
/// pass as a rotation and scale every vector it rotated. Here $q$ becomes $q / \lVert q \rVert$,
/// as in [`UnitQuaternion::from_quaternion`], which keeps a quaternion written by this crate
/// within an ulp of itself. $q$ is first divided by its largest coordinate, so the sum of squares
/// is in $[1, 4]$ and the norm neither underflows for tiny coordinates nor overflows for huge
/// ones: any finite, nonzero quaternion becomes a unit one.
///
/// # Errors
///
/// A deserializer error for a quaternion with a NaN or $\pm\infty$ coordinate
/// ([`GuidanceError::NonFinite`]), or for the zero quaternion, which is no rotation
/// ([`GuidanceError::InvalidParameter`]).
#[cfg(feature = "serde")]
fn deserialize_unit_quaternion<'de, D, T>(deserializer: D) -> Result<UnitQuaternion<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: RealField + Copy + serde::Deserialize<'de>,
{
    let quaternion = <nalgebra::Quaternion<T> as serde::Deserialize>::deserialize(deserializer)?;
    if !quaternion.coords.iter().all(ComplexField::is_finite) {
        return Err(serde::de::Error::custom(GuidanceError::NonFinite));
    }
    let largest_coordinate = quaternion.coords.amax();
    if largest_coordinate <= T::zero() {
        return Err(serde::de::Error::custom(GuidanceError::InvalidParameter));
    }
    let scaled = nalgebra::Quaternion::from_vector(quaternion.coords.unscale(largest_coordinate));
    Ok(UnitQuaternion::from_quaternion(scaled))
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
