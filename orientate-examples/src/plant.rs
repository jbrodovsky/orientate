//! Plants: the systems a guidance law steers in closed-loop tests.
//!
//! [`DoubleIntegrator`] is the baseline for configuration-space laws and
//! [`AttitudeDoubleIntegrator`] for orientation laws.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector1;
//! use orientate::GuidanceError;
//! use orientate_examples::plant::DoubleIntegrator;
//!
//! // Constant acceleration from rest: q = a t^2 / 2.
//! let mut plant = DoubleIntegrator::new(Vector1::zeros())?;
//! plant.step(&Vector1::new(2.0), 1.0)?;
//! assert_eq!(plant.position(), &Vector1::new(1.0));
//! # Ok::<(), GuidanceError>(())
//! ```

use estimate::manifold::Manifold;
use estimate::manifold::so3::{Right, So3};
use nalgebra::{ComplexField, RealField, SVector, Vector3};
use orientate::{Configuration, GuidanceError};

/// An $N$-axis double integrator, $\ddot{q} = u$, with optional per-axis saturation.
///
/// Each step clamps the commanded acceleration to $|u_j| \le a_{\max}$, integrates the
/// velocity and clamps it to $|\dot{q}_j| \le v_{\max}$, then integrates the position with the
/// trapezoidal rule; [`DoubleIntegrator::step`] gives the update.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::plant::DoubleIntegrator;
///
/// let mut plant = DoubleIntegrator::builder(Vector2::zeros()).max_velocity(1.0).build()?;
/// for _ in 0..100 {
///     plant.step(&Vector2::new(10.0, 0.0), 0.1)?;
/// }
/// assert_eq!(plant.velocity(), &Vector2::new(1.0, 0.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoubleIntegrator<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
    velocity: SVector<T, N>,
    max_velocity: Option<T>,
    max_acceleration: Option<T>,
}

impl<T: RealField + Copy, const N: usize> DoubleIntegrator<T, N> {
    /// Creates a plant at rest with no saturation.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial configuration $q_0$.
    ///
    /// # Returns
    ///
    /// The plant, with $\dot{q}_0 = 0$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `position` contains a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let plant = DoubleIntegrator::new(Vector3::new(1.0, 2.0, 3.0))?;
    /// assert_eq!(plant.velocity(), &Vector3::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(position: SVector<T, N>) -> Result<Self, GuidanceError> {
        Self::builder(position).build()
    }

    /// Starts a builder for a plant with an initial velocity or saturation.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial configuration $q_0$.
    ///
    /// # Returns
    ///
    /// A [`DoubleIntegratorBuilder`]; nothing is checked until
    /// [`DoubleIntegratorBuilder::build`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let plant = DoubleIntegrator::builder(Vector1::zeros()).velocity(Vector1::new(2.0)).build()?;
    /// assert_eq!(plant.velocity(), &Vector1::new(2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn builder(position: SVector<T, N>) -> DoubleIntegratorBuilder<T, N> {
        DoubleIntegratorBuilder {
            position,
            velocity: SVector::zeros(),
            max_velocity: None,
            max_acceleration: None,
        }
    }

    /// Advances the plant by one step.
    ///
    /// ```math
    /// \dot{q}_{k+1} = \operatorname{sat}_{v_{\max}}\left( \dot{q}_k
    ///   + \operatorname{sat}_{a_{\max}}(u_k) \Delta t \right),
    /// \qquad
    /// q_{k+1} = q_k + \tfrac{1}{2}\left( \dot{q}_k + \dot{q}_{k+1} \right) \Delta t
    /// ```
    ///
    /// Without saturation this is exact for a constant acceleration over the step.
    ///
    /// # Arguments
    ///
    /// * `acceleration` - The commanded acceleration $u_k$, before saturation.
    /// * `time_step` - The step $\Delta t > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the state has advanced.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `acceleration` or `time_step` contains a NaN or
    /// $\pm\infty$, or if the new state $q_{k+1}$, $\dot{q}_{k+1}$ overflows, and
    /// [`GuidanceError::InvalidParameter`] if `time_step` is not $> 0$. On `Err` the state is
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let mut plant = DoubleIntegrator::new(Vector1::zeros())?;
    /// assert_eq!(plant.step(&Vector1::new(1.0), 0.0), Err(GuidanceError::InvalidParameter));
    /// plant.step(&Vector1::new(1.0), 0.5)?;
    /// assert_eq!(plant.velocity(), &Vector1::new(0.5));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step(&mut self, acceleration: &SVector<T, N>, time_step: T) -> Result<(), GuidanceError> {
        if !time_step.is_finite() || !acceleration.iter().all(ComplexField::is_finite) {
            return Err(GuidanceError::NonFinite);
        }
        if time_step <= T::zero() {
            return Err(GuidanceError::InvalidParameter);
        }
        let acceleration = saturate(acceleration, self.max_acceleration);
        let velocity = saturate(&(self.velocity + acceleration * time_step), self.max_velocity);
        let half = T::one() / (T::one() + T::one());
        let position = self.position + (self.velocity + velocity) * (half * time_step);
        if !position.iter().chain(velocity.iter()).all(ComplexField::is_finite) {
            return Err(GuidanceError::NonFinite);
        }
        self.position = position;
        self.velocity = velocity;
        Ok(())
    }

    /// The current configuration.
    ///
    /// # Returns
    ///
    /// The configuration $q_k$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// assert_eq!(DoubleIntegrator::new(Vector1::new(3.0))?.position(), &Vector1::new(3.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn position(&self) -> &SVector<T, N> {
        &self.position
    }

    /// The current velocity.
    ///
    /// # Returns
    ///
    /// The velocity $\dot{q}_k$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// assert_eq!(DoubleIntegrator::new(Vector1::new(3.0))?.velocity(), &Vector1::new(0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn velocity(&self) -> &SVector<T, N> {
        &self.velocity
    }
}

/// A rotational double integrator on $SO(3)$: the body's angular acceleration is commanded.
///
/// ```math
/// \dot{\omega} = u, \qquad
/// \dot{q} = \tfrac{1}{2} \, q \otimes \begin{bmatrix} 0 \\ \omega \end{bmatrix}
/// ```
///
/// with $q$ rotating body-frame vectors into the fixed frame and $\omega$, $u$ in the body
/// frame, the conventions of an orientation [`Setpoint`](orientate::Setpoint). It is the
/// rotational baseline plant, as [`DoubleIntegrator`] is for configuration space: a rigid body
/// whose controller has already cancelled its inertia. [`AttitudeDoubleIntegrator::step`] gives
/// the update.
///
/// # Examples
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::Vector3;
/// use orientate::GuidanceError;
/// use orientate_examples::plant::AttitudeDoubleIntegrator;
///
/// // Spin up about the body z axis, coast, and stop: a quarter turn in yaw.
/// let mut plant = AttitudeDoubleIntegrator::new(So3::identity())?;
/// plant.step(&Vector3::new(0.0, 0.0, FRAC_PI_2), 1.0)?;
/// plant.step(&Vector3::new(0.0, 0.0, -FRAC_PI_2), 1.0)?;
/// assert!((plant.orientation().unit_quaternion().euler_angles().2 - FRAC_PI_2).abs() < 1e-15);
/// assert_eq!(plant.angular_velocity(), &Vector3::zeros());
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttitudeDoubleIntegrator<T: RealField + Copy> {
    orientation: So3<T, Right>,
    angular_velocity: Vector3<T>,
}

impl<T: RealField + Copy> AttitudeDoubleIntegrator<T> {
    /// Creates a plant at rest.
    ///
    /// # Arguments
    ///
    /// * `orientation` - The initial orientation $q_0$, body frame to fixed frame.
    ///
    /// # Returns
    ///
    /// The plant, with $\omega_0 = 0$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `orientation` contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not unit length to within $\sqrt{\epsilon}$
    /// (as a quaternion built with `new_unchecked` may not be).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::{UnitQuaternion, Vector3};
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::AttitudeDoubleIntegrator;
    ///
    /// let start = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3));
    /// let plant = AttitudeDoubleIntegrator::new(start)?;
    /// assert_eq!(plant.angular_velocity(), &Vector3::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(orientation: So3<T, Right>) -> Result<Self, GuidanceError> {
        if !orientation.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        if !orientation.is_valid() {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            orientation,
            angular_velocity: Vector3::zeros(),
        })
    }

    /// Advances the plant by one step.
    ///
    /// ```math
    /// \omega_{k+1} = \omega_k + u_k \Delta t, \qquad
    /// q_{k+1} = q_k \boxplus \left( \tfrac{1}{2}
    ///   \left( \omega_k + \omega_{k+1} \right) \Delta t \right)
    /// ```
    ///
    /// The rate update is exact for a constant $u_k$, and so is the rotation when $\omega$ keeps
    /// its direction over the step; otherwise the rotation is second-order accurate. `boxplus`
    /// renormalizes the quaternion each step so rounding does not accumulate in its norm.
    ///
    /// # Arguments
    ///
    /// * `angular_acceleration` - The commanded angular acceleration $u_k$, in the body frame.
    /// * `time_step` - The step $\Delta t > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the state has advanced.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `angular_acceleration` or `time_step` contains a NaN or
    /// $\pm\infty$, or if the new state overflows, and [`GuidanceError::InvalidParameter`] if
    /// `time_step` is not $> 0$. On `Err` the state is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::Vector3;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::AttitudeDoubleIntegrator;
    ///
    /// let mut plant = AttitudeDoubleIntegrator::new(So3::<f64, Right>::identity())?;
    /// assert_eq!(plant.step(&Vector3::x(), 0.0), Err(GuidanceError::InvalidParameter));
    /// plant.step(&Vector3::new(2.0, 0.0, 0.0), 0.5)?;
    /// assert_eq!(plant.angular_velocity(), &Vector3::new(1.0, 0.0, 0.0));
    /// // A quarter of a radian about x: the mean rate, 0.5 rad/s, for 0.5 s.
    /// assert!((plant.orientation().unit_quaternion().angle() - 0.25).abs() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step(&mut self, angular_acceleration: &Vector3<T>, time_step: T) -> Result<(), GuidanceError> {
        if !time_step.is_finite() || !angular_acceleration.iter().all(ComplexField::is_finite) {
            return Err(GuidanceError::NonFinite);
        }
        if time_step <= T::zero() {
            return Err(GuidanceError::InvalidParameter);
        }
        let angular_velocity = self.angular_velocity + angular_acceleration * time_step;
        let half = T::one() / (T::one() + T::one());
        let turn = (self.angular_velocity + angular_velocity) * (half * time_step);
        let orientation = self.orientation.boxplus(&turn);
        if !(orientation.is_finite() && angular_velocity.iter().all(ComplexField::is_finite)) {
            return Err(GuidanceError::NonFinite);
        }
        self.orientation = orientation;
        self.angular_velocity = angular_velocity;
        Ok(())
    }

    /// The current orientation.
    ///
    /// # Returns
    ///
    /// The orientation $q_k$, body frame to fixed frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::UnitQuaternion;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::AttitudeDoubleIntegrator;
    ///
    /// let start = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3));
    /// assert_eq!(AttitudeDoubleIntegrator::new(start)?.orientation(), &start);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn orientation(&self) -> &So3<T, Right> {
        &self.orientation
    }

    /// The current angular velocity.
    ///
    /// # Returns
    ///
    /// The angular velocity $\omega_k$, in the body frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::Vector3;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::AttitudeDoubleIntegrator;
    ///
    /// let plant = AttitudeDoubleIntegrator::new(So3::<f64, Right>::identity())?;
    /// assert_eq!(plant.angular_velocity(), &Vector3::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn angular_velocity(&self) -> &Vector3<T> {
        &self.angular_velocity
    }
}

/// Clamps each component to $\pm$`limit`, or returns `vector` unchanged when there is no limit.
fn saturate<T: RealField + Copy, const N: usize>(vector: &SVector<T, N>, limit: Option<T>) -> SVector<T, N> {
    limit.map_or(*vector, |limit| vector.map(|component| component.clamp(-limit, limit)))
}

/// Builds a [`DoubleIntegrator`] with an initial velocity or saturation.
///
/// Created by [`DoubleIntegrator::builder`].
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::plant::DoubleIntegrator;
///
/// let plant = DoubleIntegrator::builder(Vector2::zeros())
///     .max_velocity(2.0)
///     .max_acceleration(1.0)
///     .build()?;
/// assert_eq!(plant.position(), &Vector2::zeros());
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoubleIntegratorBuilder<T: RealField + Copy, const N: usize> {
    position: SVector<T, N>,
    velocity: SVector<T, N>,
    max_velocity: Option<T>,
    max_acceleration: Option<T>,
}

impl<T: RealField + Copy, const N: usize> DoubleIntegratorBuilder<T, N> {
    /// Sets the initial velocity.
    ///
    /// # Arguments
    ///
    /// * `velocity` - The initial velocity $\dot{q}_0$.
    ///
    /// # Returns
    ///
    /// The builder.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let plant = DoubleIntegrator::builder(Vector1::zeros()).velocity(Vector1::new(1.0)).build()?;
    /// assert_eq!(plant.velocity(), &Vector1::new(1.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    #[must_use]
    pub const fn velocity(mut self, velocity: SVector<T, N>) -> Self {
        self.velocity = velocity;
        self
    }

    /// Sets the per-axis velocity limit.
    ///
    /// # Arguments
    ///
    /// * `max_velocity` - The limit $v_{\max} > 0$ on each $|\dot{q}_j|$.
    ///
    /// # Returns
    ///
    /// The builder.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let builder = DoubleIntegrator::builder(Vector1::zeros()).max_velocity(0.0);
    /// assert_eq!(builder.build(), Err(GuidanceError::InvalidParameter));
    /// ```
    #[must_use]
    pub const fn max_velocity(mut self, max_velocity: T) -> Self {
        self.max_velocity = Some(max_velocity);
        self
    }

    /// Sets the per-axis acceleration limit.
    ///
    /// # Arguments
    ///
    /// * `max_acceleration` - The limit $a_{\max} > 0$ on each $|u_j|$.
    ///
    /// # Returns
    ///
    /// The builder.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let mut plant = DoubleIntegrator::builder(Vector1::zeros()).max_acceleration(1.0).build()?;
    /// plant.step(&Vector1::new(5.0), 1.0)?;
    /// assert_eq!(plant.velocity(), &Vector1::new(1.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    #[must_use]
    pub const fn max_acceleration(mut self, max_acceleration: T) -> Self {
        self.max_acceleration = Some(max_acceleration);
        self
    }

    /// Checks every value and builds the plant.
    ///
    /// # Returns
    ///
    /// The checked [`DoubleIntegrator`].
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any value is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a limit is not $> 0$ or the initial velocity
    /// exceeds the velocity limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_examples::plant::DoubleIntegrator;
    ///
    /// let builder = DoubleIntegrator::builder(Vector1::new(f64::NAN));
    /// assert_eq!(builder.build(), Err(GuidanceError::NonFinite));
    /// ```
    pub fn build(self) -> Result<DoubleIntegrator<T, N>, GuidanceError> {
        let values = self.position.iter().chain(self.velocity.iter());
        let limits = self.max_velocity.iter().chain(self.max_acceleration.iter());
        if !values.chain(limits.clone()).all(ComplexField::is_finite) {
            return Err(GuidanceError::NonFinite);
        }
        let limits_positive = limits.into_iter().all(|limit| *limit > T::zero());
        let velocity_within = self.max_velocity.is_none_or(|limit| self.velocity.amax() <= limit);
        if !(limits_positive && velocity_within) {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(DoubleIntegrator {
            position: self.position,
            velocity: self.velocity,
            max_velocity: self.max_velocity,
            max_acceleration: self.max_acceleration,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{AttitudeDoubleIntegrator, DoubleIntegrator};
    use estimate::manifold::Manifold;
    use estimate::manifold::so3::{Right, So3};
    use nalgebra::{Quaternion, UnitQuaternion, Vector1, Vector3};
    use orientate::GuidanceError;

    #[test]
    fn attitude_spin_is_exact_about_a_fixed_axis() {
        // A constant body rate about a fixed axis integrates to Exp(ω t), step by step.
        let start: So3<f64, Right> = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(0.4, -0.2, 1.0));
        let rate = Vector3::new(0.3, -0.5, 0.2);
        let mut plant = AttitudeDoubleIntegrator::new(start).unwrap();
        plant.step(&(rate / 0.01), 0.01).unwrap();
        for _ in 0..999 {
            plant.step(&Vector3::zeros(), 0.01).unwrap();
        }
        let expected = start.boxplus(&(rate * (10.0 - 0.005)));
        assert!(
            plant
                .orientation()
                .unit_quaternion()
                .angle_to(expected.unit_quaternion())
                < 1e-12
        );
        assert!((plant.orientation().unit_quaternion().coords.norm() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn attitude_rejections_leave_the_state_unchanged() {
        let corrupt =
            So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(f64::NAN, 0.0, 0.0, 0.0)));
        assert_eq!(AttitudeDoubleIntegrator::new(corrupt), Err(GuidanceError::NonFinite));
        let mut plant = AttitudeDoubleIntegrator::new(So3::<f32, Right>::identity()).unwrap();
        plant.step(&Vector3::new(0.1, 0.0, 0.0), 1.0).unwrap();
        let before = plant;
        let cases = [
            (Vector3::new(f32::NAN, 0.0, 0.0), 0.1, GuidanceError::NonFinite),
            (Vector3::zeros(), f32::INFINITY, GuidanceError::NonFinite),
            (Vector3::zeros(), 0.0, GuidanceError::InvalidParameter),
            (Vector3::zeros(), -0.1, GuidanceError::InvalidParameter),
            // A finite command whose integrated rate overflows f32.
            (Vector3::new(1e30, 0.0, 0.0), 1e10, GuidanceError::NonFinite),
        ];
        for (angular_acceleration, time_step, expected) in cases {
            assert_eq!(plant.step(&angular_acceleration, time_step), Err(expected));
            assert_eq!(plant, before);
        }
    }

    #[test]
    fn exact_for_constant_acceleration() {
        let mut plant = DoubleIntegrator::builder(Vector1::new(1.0_f64))
            .velocity(Vector1::new(2.0))
            .build()
            .unwrap();
        for _ in 0..10 {
            plant.step(&Vector1::new(-0.5), 0.1).unwrap();
        }
        // q = q0 + v0 t + a t^2 / 2 at t = 1.
        assert!((plant.position().x - (1.0 + 2.0 - 0.25)).abs() < 1e-12);
        assert!((plant.velocity().x - 1.5).abs() < 1e-12);
    }

    #[test]
    fn rejections_leave_state_unchanged() {
        let mut plant = DoubleIntegrator::new(Vector3::new(1.0_f32, 2.0, 3.0)).unwrap();
        plant.step(&Vector3::repeat(1.0), 0.1).unwrap();
        let before = plant;
        let cases = [
            (Vector3::new(f32::NAN, 0.0, 0.0), 0.1, GuidanceError::NonFinite),
            (Vector3::zeros(), f32::INFINITY, GuidanceError::NonFinite),
            (Vector3::zeros(), -0.1, GuidanceError::InvalidParameter),
            // Finite inputs whose integrated velocity and position overflow f32.
            (Vector3::new(1e30, 0.0, 0.0), 1e10, GuidanceError::NonFinite),
        ];
        for (acceleration, time_step, expected) in cases {
            assert_eq!(plant.step(&acceleration, time_step), Err(expected));
            assert_eq!(plant, before);
        }
    }

    #[test]
    fn builder_rejects_bad_limits() {
        let start = Vector1::new(0.0);
        assert_eq!(
            DoubleIntegrator::builder(start).max_acceleration(-1.0).build(),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            DoubleIntegrator::builder(start).max_velocity(f64::NAN).build(),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            DoubleIntegrator::builder(start)
                .velocity(Vector1::new(2.0))
                .max_velocity(1.0)
                .build(),
            Err(GuidanceError::InvalidParameter)
        );
    }
}
