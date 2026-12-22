//! Homing simulation primitives: target motion models and a point-mass interceptor.
//!
//! [`TargetModel`] generates a target's position, velocity and acceleration as a function of
//! time for closed-loop homing tests in $N$ dimensions. Four deterministic models are provided:
//! [`StationaryTarget`], [`ConstantVelocityTarget`], [`ConstantAccelerationTarget`] and
//! [`WeavingTarget`], each evaluated analytically so there is no integration drift.
//!
//! [`HomingVehicle`] is a point-mass interceptor with an acceleration limit $a_{\max}$ and an
//! optional first-order autopilot lag $\tau \ge 0$:
//!
//! ```math
//! \tau \dot{a} + a = \operatorname{sat}_{a_{\max}}(a_c), \qquad
//! \dot{v} = a, \qquad
//! \dot{p} = v
//! ```
//!
//! When $\tau = 0$ the vehicle applies the saturated command instantaneously. Both modes
//! integrate in closed form over each step.
//!
//! # Examples
//!
//! A constant-acceleration target paired with an ideal interceptor builds an [`Engagement`]:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate_examples::homing::{ConstantAccelerationTarget, HomingVehicle, TargetModel};
//!
//! let target = ConstantAccelerationTarget::new(
//!     Vector2::new(1000.0, 0.0),
//!     Vector2::new(-50.0, 0.0),
//!     Vector2::new(0.0, 10.0),
//! )?;
//! let (target_state, target_acceleration) = target.state(2.0)?;
//! assert_eq!(target_state.position, Vector2::new(900.0, 20.0));
//! let pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(200.0, 0.0), 100.0, 0.0)?;
//! let engagement = pursuer.engagement(&target_state, &target_acceleration);
//! assert!(engagement.is_finite());
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, SVector};
use orientate::GuidanceError;
use orientate::vehicle::VehicleState;
use orientate::vehicle::pronav::Engagement;

/// A target's kinematic state `(state, acceleration)` at a given time.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate_examples::homing::TargetState;
///
/// let target: TargetState<f64, 2> = (VehicleState::new(Vector2::zeros(), Vector2::zeros()), Vector2::zeros());
/// assert_eq!(target.1, Vector2::zeros());
/// ```
pub type TargetState<T, const N: usize> = (VehicleState<T, N>, SVector<T, N>);

/// A deterministic target trajectory returning state and acceleration at time $t$.
///
/// # For implementors
///
/// Return [`GuidanceError::NonFinite`] if `time` or any computed component is a NaN or
/// $\pm\infty$.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::homing::{StationaryTarget, TargetModel};
///
/// let target = StationaryTarget::new(Vector2::new(500.0, -100.0))?;
/// let (state, acceleration) = target.state(10.0)?;
/// assert_eq!(state.position, Vector2::new(500.0, -100.0));
/// assert_eq!(acceleration, Vector2::zeros());
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait TargetModel<const N: usize> {
    /// The real scalar, `f32` or `f64`.
    type Scalar: RealField + Copy;

    /// Evaluates the target's state and acceleration at time `time`.
    ///
    /// # Arguments
    ///
    /// * `time` - The simulation time $t$, in seconds.
    ///
    /// # Returns
    ///
    /// The pair `(state, acceleration)` in the shared inertial frame.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `time` or any output component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::{ConstantVelocityTarget, TargetModel};
    ///
    /// let target = ConstantVelocityTarget::new(Vector2::zeros(), Vector2::new(10.0, -5.0))?;
    /// let (state, acceleration) = target.state(3.0)?;
    /// assert_eq!(state.position, Vector2::new(30.0, -15.0));
    /// assert_eq!(acceleration, Vector2::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn state(&self, time: Self::Scalar) -> Result<TargetState<Self::Scalar, N>, GuidanceError>;
}

/// A stationary target at a fixed position $p(t) = p_0$.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::GuidanceError;
/// use orientate_examples::homing::{StationaryTarget, TargetModel};
///
/// let target = StationaryTarget::new(Vector3::new(10.0, 20.0, 30.0))?;
/// let (state, acceleration) = target.state(42.0)?;
/// assert_eq!(state.velocity, Vector3::zeros());
/// assert_eq!(acceleration, Vector3::zeros());
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StationaryTarget<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> StationaryTarget<T, N> {
    /// Creates a stationary target.
    ///
    /// # Arguments
    ///
    /// * `position` - The fixed position $p_0$.
    ///
    /// # Returns
    ///
    /// The stationary target.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `position` contains a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::StationaryTarget;
    ///
    /// assert_eq!(StationaryTarget::new(Vector2::new(f64::NAN, 0.0)), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(position: SVector<T, N>) -> Result<Self, GuidanceError> {
        finite_vector(&position)?;
        Ok(Self { position })
    }
}

impl<T: RealField + Copy, const N: usize> TargetModel<N> for StationaryTarget<T, N> {
    type Scalar = T;

    fn state(&self, time: T) -> Result<TargetState<T, N>, GuidanceError> {
        finite(time)?;
        Ok((VehicleState::new(self.position, SVector::zeros()), SVector::zeros()))
    }
}

/// A non-maneuvering target moving at constant velocity.
///
/// ```math
/// p(t) = p_0 + v_0 t, \qquad v(t) = v_0, \qquad a(t) = 0
/// ```
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::homing::{ConstantVelocityTarget, TargetModel};
///
/// let target = ConstantVelocityTarget::new(Vector2::new(100.0, 0.0), Vector2::new(-10.0, 5.0))?;
/// let (state, _) = target.state(4.0)?;
/// assert_eq!(state.position, Vector2::new(60.0, 20.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantVelocityTarget<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
    velocity: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> ConstantVelocityTarget<T, N> {
    /// Creates a constant-velocity target.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial position $p_0$ at $t = 0$.
    /// * `velocity` - The constant velocity $v_0$.
    ///
    /// # Returns
    ///
    /// The target.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either vector contains a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::ConstantVelocityTarget;
    ///
    /// assert_eq!(
    ///     ConstantVelocityTarget::new(Vector2::zeros(), Vector2::new(f64::INFINITY, 0.0)),
    ///     Err(GuidanceError::NonFinite)
    /// );
    /// ```
    pub fn new(position: SVector<T, N>, velocity: SVector<T, N>) -> Result<Self, GuidanceError> {
        finite_vector(&position)?;
        finite_vector(&velocity)?;
        Ok(Self { position, velocity })
    }
}

impl<T: RealField + Copy, const N: usize> TargetModel<N> for ConstantVelocityTarget<T, N> {
    type Scalar = T;

    fn state(&self, time: T) -> Result<TargetState<T, N>, GuidanceError> {
        let time = finite(time)?;
        let position = self.position + self.velocity * time;
        finite_vector(&position)?;
        Ok((VehicleState::new(position, self.velocity), SVector::zeros()))
    }
}

/// A maneuvering target with constant acceleration (step maneuver).
///
/// ```math
/// p(t) = p_0 + v_0 t + \tfrac{1}{2} a_0 t^2, \qquad
/// v(t) = v_0 + a_0 t, \qquad
/// a(t) = a_0
/// ```
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::homing::{ConstantAccelerationTarget, TargetModel};
///
/// let target = ConstantAccelerationTarget::new(Vector2::zeros(), Vector2::zeros(), Vector2::new(0.0, 20.0))?;
/// let (state, acceleration) = target.state(3.0)?;
/// assert_eq!(state.position, Vector2::new(0.0, 90.0));
/// assert_eq!(state.velocity, Vector2::new(0.0, 60.0));
/// assert_eq!(acceleration, Vector2::new(0.0, 20.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantAccelerationTarget<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
    velocity: SVector<T, N>,
    acceleration: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> ConstantAccelerationTarget<T, N> {
    /// Creates a constant-acceleration target.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial position $p_0$ at $t = 0$.
    /// * `velocity` - The initial velocity $v_0$ at $t = 0$.
    /// * `acceleration` - The constant acceleration $a_0$.
    ///
    /// # Returns
    ///
    /// The target.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any vector contains a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::ConstantAccelerationTarget;
    ///
    /// assert_eq!(
    ///     ConstantAccelerationTarget::new(Vector2::zeros(), Vector2::zeros(), Vector2::new(f64::NAN, 0.0)),
    ///     Err(GuidanceError::NonFinite)
    /// );
    /// ```
    pub fn new(
        position: SVector<T, N>,
        velocity: SVector<T, N>,
        acceleration: SVector<T, N>,
    ) -> Result<Self, GuidanceError> {
        finite_vector(&position)?;
        finite_vector(&velocity)?;
        finite_vector(&acceleration)?;
        Ok(Self {
            position,
            velocity,
            acceleration,
        })
    }
}

impl<T: RealField + Copy, const N: usize> TargetModel<N> for ConstantAccelerationTarget<T, N> {
    type Scalar = T;

    fn state(&self, time: T) -> Result<TargetState<T, N>, GuidanceError> {
        let time = finite(time)?;
        let half = T::one() / (T::one() + T::one());
        let velocity = self.velocity + self.acceleration * time;
        let position = self.position + self.velocity * time + self.acceleration * (half * time * time);
        finite_vector(&velocity)?;
        finite_vector(&position)?;
        Ok((VehicleState::new(position, velocity), self.acceleration))
    }
}

/// A weaving target performing a sinusoidal maneuver $a(t) = a_{\text{amp}} \sin(\omega t)$.
///
/// Integrated analytically from $(p_0, v_0)$ at $t = 0$:
///
/// ```math
/// v(t) = v_0 + a_{\text{amp}} \frac{1 - \cos(\omega t)}{\omega}, \qquad
/// p(t) = p_0 + v_0 t + a_{\text{amp}} \frac{\omega t - \sin(\omega t)}{\omega^2}
/// ```
///
/// # Examples
///
/// ```
/// use core::f64::consts::PI;
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::homing::{TargetModel, WeavingTarget};
///
/// let target = WeavingTarget::new(Vector2::zeros(), Vector2::new(100.0, 0.0), Vector2::new(0.0, 20.0), 1.0)?;
/// let (state, acceleration) = target.state(PI)?;
/// assert!((state.velocity.y - 40.0).abs() < 1e-12);
/// assert!(acceleration.y.abs() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeavingTarget<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
    velocity: SVector<T, N>,
    amplitude: SVector<T, N>,
    angular_frequency: T,
}

impl<T: RealField + Copy, const N: usize> WeavingTarget<T, N> {
    /// Creates a sinusoidally weaving target.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial position $p_0$ at $t = 0$.
    /// * `velocity` - The initial velocity $v_0$ at $t = 0$.
    /// * `amplitude` - The peak acceleration vector $a_{\text{amp}}$.
    /// * `angular_frequency` - The weave angular frequency $\omega > 0$, in rad/s.
    ///
    /// # Returns
    ///
    /// The weaving target.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `angular_frequency` is not $> 0$ or its inverse
    /// overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::WeavingTarget;
    ///
    /// assert_eq!(
    ///     WeavingTarget::new(Vector2::zeros(), Vector2::zeros(), Vector2::new(0.0, 10.0), 0.0),
    ///     Err(GuidanceError::InvalidParameter)
    /// );
    /// ```
    pub fn new(
        position: SVector<T, N>,
        velocity: SVector<T, N>,
        amplitude: SVector<T, N>,
        angular_frequency: T,
    ) -> Result<Self, GuidanceError> {
        finite_vector(&position)?;
        finite_vector(&velocity)?;
        finite_vector(&amplitude)?;
        let angular_frequency = positive(angular_frequency)?;
        if !angular_frequency.recip().is_finite() {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            position,
            velocity,
            amplitude,
            angular_frequency,
        })
    }
}

impl<T: RealField + Copy, const N: usize> TargetModel<N> for WeavingTarget<T, N> {
    type Scalar = T;

    fn state(&self, time: T) -> Result<TargetState<T, N>, GuidanceError> {
        let time = finite(time)?;
        let phase = finite(self.angular_frequency * time)?;
        let acceleration = self.amplitude * phase.sin();
        let velocity_scale = (T::one() - phase.cos()) / self.angular_frequency;
        let position_scale = (phase - phase.sin()) / (self.angular_frequency * self.angular_frequency);
        let velocity = self.velocity + self.amplitude * velocity_scale;
        let position = self.position + self.velocity * time + self.amplitude * position_scale;
        finite_vector(&acceleration)?;
        finite_vector(&velocity)?;
        finite_vector(&position)?;
        Ok((VehicleState::new(position, velocity), acceleration))
    }
}

/// A point-mass homing vehicle with acceleration saturation and optional first-order lag.
///
/// The commanded acceleration $a_c$ is clamped in norm to $a_{\max}$ before entering the
/// first-order autopilot lag with time constant $\tau \ge 0$:
///
/// ```math
/// \tau \dot{a} + a = \operatorname{sat}_{a_{\max}}(a_c), \qquad
/// \dot{v} = a, \qquad
/// \dot{p} = v
/// ```
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::homing::HomingVehicle;
///
/// // Ideal response (tau = 0): constant acceleration 10 m/s^2 for 2 s moves 20 m.
/// let mut vehicle = HomingVehicle::new(Vector2::zeros(), Vector2::zeros(), 50.0, 0.0)?;
/// vehicle.step(&Vector2::new(0.0, 10.0), 2.0)?;
/// assert_eq!(vehicle.velocity(), &Vector2::new(0.0, 20.0));
/// assert_eq!(vehicle.position(), &Vector2::new(0.0, 20.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HomingVehicle<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
    velocity: SVector<T, N>,
    acceleration: SVector<T, N>,
    max_acceleration: T,
    time_constant: T,
}

impl<T: RealField + Copy, const N: usize> HomingVehicle<T, N> {
    /// Creates a homing vehicle starting with zero achieved acceleration.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial position $p_0$.
    /// * `velocity` - The initial velocity $v_0$.
    /// * `max_acceleration` - The acceleration limit $a_{\max} > 0$.
    /// * `time_constant` - The first-order autopilot lag $\tau \ge 0$, in seconds (`0` for ideal
    ///   instantaneous response).
    ///
    /// # Returns
    ///
    /// The vehicle.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `max_acceleration` is not $> 0$ or `time_constant`
    /// is $< 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// assert_eq!(
    ///     HomingVehicle::new(Vector2::zeros(), Vector2::zeros(), 100.0, -0.1),
    ///     Err(GuidanceError::InvalidParameter)
    /// );
    /// ```
    pub fn new(
        position: SVector<T, N>,
        velocity: SVector<T, N>,
        max_acceleration: T,
        time_constant: T,
    ) -> Result<Self, GuidanceError> {
        finite_vector(&position)?;
        finite_vector(&velocity)?;
        let max_acceleration = positive(max_acceleration)?;
        let time_constant = non_negative(time_constant)?;
        Ok(Self {
            position,
            velocity,
            acceleration: SVector::zeros(),
            max_acceleration,
            time_constant,
        })
    }

    /// Advances the vehicle state over one step with the commanded acceleration held constant.
    ///
    /// For $\tau > 0$ and saturated command $a_s$, letting $e = \exp(-\Delta t / \tau)$ and
    /// $\Delta a = a_k - a_s$:
    ///
    /// ```math
    /// \begin{aligned}
    /// a_{k+1} &= a_s + \Delta a \, e, \\
    /// v_{k+1} &= v_k + a_s \Delta t + \Delta a \, \tau (1 - e), \\
    /// p_{k+1} &= p_k + v_k \Delta t + \tfrac{1}{2} a_s \Delta t^2
    ///   + \Delta a \, \tau \left( \Delta t - \tau (1 - e) \right)
    /// \end{aligned}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `commanded_acceleration` - The acceleration command $a_c$ before saturation.
    /// * `time_step` - The step $\Delta t > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the state has advanced.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input or resulting state component is a NaN or
    /// $\pm\infty$, and [`GuidanceError::InvalidParameter`] if `time_step` is not $> 0$. On `Err`
    /// the state is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// let mut vehicle = HomingVehicle::new(Vector2::zeros(), Vector2::zeros(), 10.0, 0.0)?;
    /// vehicle.step(&Vector2::new(100.0, 0.0), 1.0)?;
    /// assert_eq!(vehicle.acceleration(), &Vector2::new(10.0, 0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step(&mut self, commanded_acceleration: &SVector<T, N>, time_step: T) -> Result<(), GuidanceError> {
        finite_vector(commanded_acceleration)?;
        let time_step = positive(time_step)?;
        let saturated = saturate(commanded_acceleration, self.max_acceleration)?;
        let half = T::one() / (T::one() + T::one());
        let (acceleration, velocity, position) = if self.time_constant == T::zero() {
            let velocity = self.velocity + saturated * time_step;
            let position = self.position + self.velocity * time_step + saturated * (half * time_step * time_step);
            (saturated, velocity, position)
        } else {
            let decay = (-time_step / self.time_constant).exp();
            let one_minus_decay = T::one() - decay;
            let delta = self.acceleration - saturated;
            let acceleration = saturated + delta * decay;
            let velocity = self.velocity + saturated * time_step + delta * (self.time_constant * one_minus_decay);
            let position = self.position
                + self.velocity * time_step
                + saturated * (half * time_step * time_step)
                + delta * (self.time_constant * (time_step - self.time_constant * one_minus_decay));
            (acceleration, velocity, position)
        };
        finite_vector(&acceleration)?;
        finite_vector(&velocity)?;
        finite_vector(&position)?;
        self.acceleration = acceleration;
        self.velocity = velocity;
        self.position = position;
        Ok(())
    }

    /// The current position.
    ///
    /// # Returns
    ///
    /// The position $p_k$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// let vehicle = HomingVehicle::new(Vector2::new(1.0, 2.0), Vector2::zeros(), 10.0, 0.0)?;
    /// assert_eq!(vehicle.position(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn position(&self) -> &SVector<T, N> {
        &self.position
    }

    /// The current velocity.
    ///
    /// # Returns
    ///
    /// The velocity $v_k$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// let vehicle = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, 0.0), 100.0, 0.1)?;
    /// assert_eq!(vehicle.velocity(), &Vector2::new(300.0, 0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn velocity(&self) -> &SVector<T, N> {
        &self.velocity
    }

    /// The current achieved acceleration.
    ///
    /// # Returns
    ///
    /// The acceleration $a_k$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// let vehicle = HomingVehicle::new(Vector2::zeros(), Vector2::zeros(), 50.0, 0.2)?;
    /// assert_eq!(vehicle.acceleration(), &Vector2::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn acceleration(&self) -> &SVector<T, N> {
        &self.acceleration
    }

    /// The acceleration limit.
    ///
    /// # Returns
    ///
    /// The limit $a_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// assert_eq!(HomingVehicle::new(Vector2::zeros(), Vector2::zeros(), 80.0, 0.1)?.max_acceleration(), 80.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_acceleration(&self) -> T {
        self.max_acceleration
    }

    /// The autopilot lag time constant.
    ///
    /// # Returns
    ///
    /// The time constant $\tau$, in seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// assert_eq!(HomingVehicle::new(Vector2::zeros(), Vector2::zeros(), 80.0, 0.15)?.time_constant(), 0.15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn time_constant(&self) -> T {
        self.time_constant
    }

    /// The vehicle's position and velocity as a [`VehicleState`].
    ///
    /// # Returns
    ///
    /// The current state $(p_k, v_k)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// let vehicle = HomingVehicle::new(Vector2::new(1.0, 2.0), Vector2::new(3.0, 4.0), 10.0, 0.0)?;
    /// assert_eq!(vehicle.vehicle_state().velocity, Vector2::new(3.0, 4.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn vehicle_state(&self) -> VehicleState<T, N> {
        VehicleState::new(self.position, self.velocity)
    }

    /// Builds an [`Engagement`] pairing this vehicle with a target.
    ///
    /// # Arguments
    ///
    /// * `target` - The target's position and velocity.
    /// * `target_acceleration` - The target's acceleration.
    ///
    /// # Returns
    ///
    /// The engagement read by homing laws.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate_examples::homing::HomingVehicle;
    ///
    /// let vehicle = HomingVehicle::new(Vector2::zeros(), Vector2::new(200.0, 0.0), 100.0, 0.0)?;
    /// let target = VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::zeros());
    /// let engagement = vehicle.engagement(&target, &Vector2::zeros());
    /// assert_eq!(engagement.target.position.x, 1000.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn engagement(
        &self,
        target: &VehicleState<T, N>,
        target_acceleration: &SVector<T, N>,
    ) -> Engagement<T, N> {
        Engagement::new(self.vehicle_state(), *target, *target_acceleration)
    }
}

/// Returns `value` if it is finite.
fn finite<T: RealField + Copy>(value: T) -> Result<T, GuidanceError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Returns `value` if it is finite and $> 0$.
fn positive<T: RealField + Copy>(value: T) -> Result<T, GuidanceError> {
    if finite(value)? > T::zero() {
        Ok(value)
    } else {
        Err(GuidanceError::InvalidParameter)
    }
}

/// Returns `value` if it is finite and $\ge 0$.
fn non_negative<T: RealField + Copy>(value: T) -> Result<T, GuidanceError> {
    if finite(value)? >= T::zero() {
        Ok(value)
    } else {
        Err(GuidanceError::InvalidParameter)
    }
}

/// Checks that every component of `vector` is finite.
fn finite_vector<T: RealField + Copy, const N: usize>(vector: &SVector<T, N>) -> Result<(), GuidanceError> {
    if vector.iter().all(ComplexField::is_finite) {
        Ok(())
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Clamps `vector` in Euclidean norm to `max_magnitude`, without overflowing on large components.
fn saturate<T: RealField + Copy, const N: usize>(
    vector: &SVector<T, N>,
    max_magnitude: T,
) -> Result<SVector<T, N>, GuidanceError> {
    let peak = vector.amax();
    if peak == T::zero() {
        return Ok(SVector::zeros());
    }
    let scaled = vector.unscale(peak);
    let norm_scaled = scaled.norm();
    let magnitude = peak * norm_scaled;
    if magnitude <= max_magnitude {
        Ok(*vector)
    } else {
        let clamped = scaled * (max_magnitude / norm_scaled);
        finite_vector(&clamped)?;
        Ok(clamped)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConstantAccelerationTarget, ConstantVelocityTarget, HomingVehicle, StationaryTarget, TargetModel, WeavingTarget,
    };
    use core::f64::consts::TAU;
    use nalgebra::Vector2;
    use orientate::GuidanceError;

    #[test]
    fn target_models_match_analytic_motion() {
        let stationary = StationaryTarget::new(Vector2::new(5.0, -3.0)).unwrap();
        let (state, accel) = stationary.state(12.0).unwrap();
        assert_eq!(
            (state.position, state.velocity, accel),
            (Vector2::new(5.0, -3.0), Vector2::zeros(), Vector2::zeros())
        );
        assert_eq!(stationary.state(f64::NAN), Err(GuidanceError::NonFinite));

        let constant_velocity = ConstantVelocityTarget::new(Vector2::new(1.0, 2.0), Vector2::new(3.0, -4.0)).unwrap();
        let (state, accel) = constant_velocity.state(5.0).unwrap();
        assert_eq!(state.position, Vector2::new(16.0, -18.0));
        assert_eq!(accel, Vector2::zeros());

        let constant_accel =
            ConstantAccelerationTarget::new(Vector2::zeros(), Vector2::new(10.0, 0.0), Vector2::new(-2.0, 4.0))
                .unwrap();
        let (state, accel) = constant_accel.state(2.0).unwrap();
        assert_eq!(state.position, Vector2::new(16.0, 8.0));
        assert_eq!(state.velocity, Vector2::new(6.0, 8.0));
        assert_eq!(accel, Vector2::new(-2.0, 4.0));

        let omega = 2.0;
        let weave = WeavingTarget::new(
            Vector2::zeros(),
            Vector2::new(50.0, 0.0),
            Vector2::new(0.0, 12.0),
            omega,
        )
        .unwrap();
        let period = TAU / omega;
        let (state, accel) = weave.state(period).unwrap();
        assert!((state.position - Vector2::new(50.0 * period, 12.0 * period / omega)).norm() < 1e-12);
        assert!((state.velocity - Vector2::new(50.0, 0.0)).norm() < 1e-12);
        assert!(accel.norm() < 1e-12);
    }

    #[test]
    fn lagged_interceptor_matches_fine_integration_and_saturates() {
        let mut coarse = HomingVehicle::new(Vector2::zeros(), Vector2::new(100.0, 0.0), 30.0, 0.2).unwrap();
        coarse.step(&Vector2::new(0.0, 60.0), 1.0).unwrap();
        let mut fine = HomingVehicle::new(Vector2::zeros(), Vector2::new(100.0, 0.0), 30.0, 0.2).unwrap();
        for _ in 0..1000 {
            fine.step(&Vector2::new(0.0, 60.0), 0.001).unwrap();
        }
        assert!((coarse.position() - fine.position()).norm() < 1e-10);
        assert!((coarse.velocity() - fine.velocity()).norm() < 1e-11);
        assert!((coarse.acceleration() - fine.acceleration()).norm() < 1e-12);
        assert!(coarse.acceleration().norm() <= 30.0);

        let before = coarse;
        assert_eq!(
            coarse.step(&Vector2::new(f64::NAN, 0.0), 0.1),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            coarse.step(&Vector2::zeros(), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(coarse, before);
    }
}
