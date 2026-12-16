//! A planar arm with two revolute joints: the joint-space plant for configuration-space laws.
//!
//! The configuration is the joint angles $q = (\theta_1, \theta_2)$: the shoulder angle from the
//! $x$ axis and the elbow angle from the upper arm, in radians. The arm is kinematic: each joint
//! follows its commanded acceleration, as a [`DoubleIntegrator`] does, with no masses or gravity,
//! so a guidance law is judged on its setpoints rather than on a controller's torque limits.
//! Forward kinematics map the joint angles to the end effector, so tracking can be measured in
//! the task space as well:
//!
//! ```math
//! p(q) = l_1 \begin{pmatrix} \cos\theta_1 \\ \sin\theta_1 \end{pmatrix}
//!   + l_2 \begin{pmatrix} \cos(\theta_1 + \theta_2) \\ \sin(\theta_1 + \theta_2) \end{pmatrix}
//! ```
//!
//! with the upper-arm length $l_1$ and the forearm length $l_2$.
//!
//! # Examples
//!
//! Straight out along $x$, then the elbow bent a right angle:
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate_examples::arm::TwoLinkArm;
//!
//! let arm = TwoLinkArm::new(0.4, 0.3, Vector2::zeros())?;
//! assert_eq!(arm.end_effector()?, Vector2::new(0.7, 0.0));
//! let bent = arm.forward_kinematics(&Vector2::new(0.0, FRAC_PI_2))?;
//! assert!((bent - Vector2::new(0.4, 0.3)).norm() < 1e-12);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{RealField, Vector2};
use orientate::GuidanceError;

use crate::plant::DoubleIntegrator;

/// A planar 2-link arm: its link lengths and the state of its two joints.
///
/// # Invariant
///
/// Both link lengths are finite and $> 0$ with a finite sum, and the joint state is finite.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::arm::TwoLinkArm;
///
/// // Accelerate the shoulder from rest for a second.
/// let mut arm = TwoLinkArm::new(0.4_f64, 0.3, Vector2::zeros())?;
/// for _ in 0..100 {
///     arm.step(&Vector2::new(1.0, 0.0), 0.01)?;
/// }
/// assert!((arm.joint_angles().x - 0.5).abs() < 1e-12);
/// assert!((arm.joint_velocities().x - 1.0).abs() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoLinkArm<T: RealField + Copy> {
    upper_arm_length: T,
    forearm_length: T,
    joints: DoubleIntegrator<T, 2>,
}

impl<T: RealField + Copy> TwoLinkArm<T> {
    /// Creates an arm at rest.
    ///
    /// # Arguments
    ///
    /// * `upper_arm_length` - The shoulder-to-elbow length $l_1 > 0$.
    /// * `forearm_length` - The elbow-to-end-effector length $l_2 > 0$.
    /// * `joint_angles` - The initial joint angles $q_0 = (\theta_1, \theta_2)$, in radians.
    ///
    /// # Returns
    ///
    /// The arm, with $\dot{q}_0 = 0$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if a length or a joint angle is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if a length is not $> 0$ or $l_1 + l_2$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// assert!(TwoLinkArm::new(0.4, 0.3, Vector2::zeros()).is_ok());
    /// assert_eq!(TwoLinkArm::new(0.0, 0.3, Vector2::zeros()), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(TwoLinkArm::new(0.4, 0.3, Vector2::new(f64::NAN, 0.0)), Err(GuidanceError::NonFinite));
    /// assert_eq!(TwoLinkArm::new(0.0, f64::NAN, Vector2::zeros()), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(upper_arm_length: T, forearm_length: T, joint_angles: Vector2<T>) -> Result<Self, GuidanceError> {
        // Every input is checked finite first, so a NaN is reported as such whatever else is wrong.
        if !(upper_arm_length.is_finite() && forearm_length.is_finite()) {
            return Err(GuidanceError::NonFinite);
        }
        let joints = DoubleIntegrator::new(joint_angles)?;
        let lengths_positive = upper_arm_length > T::zero() && forearm_length > T::zero();
        if !(lengths_positive && (upper_arm_length + forearm_length).is_finite()) {
            return Err(GuidanceError::InvalidParameter);
        }
        Ok(Self {
            upper_arm_length,
            forearm_length,
            joints,
        })
    }

    /// Advances the joints by one step.
    ///
    /// ```math
    /// \dot{q}_{k+1} = \dot{q}_k + u_k \Delta t,
    /// \qquad
    /// q_{k+1} = q_k + \tfrac{1}{2}\left( \dot{q}_k + \dot{q}_{k+1} \right) \Delta t
    /// ```
    ///
    /// # Arguments
    ///
    /// * `joint_acceleration` - The commanded joint acceleration $u_k$, in rad/s$^2$.
    /// * `time_step` - The step $\Delta t > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the joints have advanced.
    ///
    /// # Errors
    ///
    /// As [`DoubleIntegrator::step`]: [`GuidanceError::NonFinite`] for a NaN or $\pm\infty$ in
    /// the inputs or an overflowing state, and [`GuidanceError::InvalidParameter`] if
    /// `time_step` is not $> 0$. On `Err` the arm is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// let mut arm = TwoLinkArm::new(0.4, 0.3, Vector2::zeros())?;
    /// arm.step(&Vector2::new(0.0, 2.0), 0.5)?;
    /// assert_eq!(arm.joint_velocities(), &Vector2::new(0.0, 1.0));
    /// assert_eq!(arm.step(&Vector2::zeros(), 0.0), Err(GuidanceError::InvalidParameter));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step(&mut self, joint_acceleration: &Vector2<T>, time_step: T) -> Result<(), GuidanceError> {
        self.joints.step(joint_acceleration, time_step)
    }

    /// The current joint angles.
    ///
    /// # Returns
    ///
    /// The joint angles $q_k = (\theta_1, \theta_2)$, in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// let arm = TwoLinkArm::new(0.4, 0.3, Vector2::new(0.1, 0.2))?;
    /// assert_eq!(arm.joint_angles(), &Vector2::new(0.1, 0.2));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn joint_angles(&self) -> &Vector2<T> {
        self.joints.position()
    }

    /// The current joint velocities.
    ///
    /// # Returns
    ///
    /// The joint velocities $\dot{q}_k$, in rad/s.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// assert_eq!(TwoLinkArm::new(0.4, 0.3, Vector2::zeros())?.joint_velocities(), &Vector2::zeros());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn joint_velocities(&self) -> &Vector2<T> {
        self.joints.velocity()
    }

    /// The shoulder-to-elbow length.
    ///
    /// # Returns
    ///
    /// The upper-arm length $l_1 > 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// assert_eq!(TwoLinkArm::new(0.4, 0.3, Vector2::zeros())?.upper_arm_length(), 0.4);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn upper_arm_length(&self) -> T {
        self.upper_arm_length
    }

    /// The elbow-to-end-effector length.
    ///
    /// # Returns
    ///
    /// The forearm length $l_2 > 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// assert_eq!(TwoLinkArm::new(0.4, 0.3, Vector2::zeros())?.forearm_length(), 0.3);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn forearm_length(&self) -> T {
        self.forearm_length
    }

    /// Maps joint angles to the end-effector position.
    ///
    /// ```math
    /// p(q) = \begin{pmatrix}
    ///   l_1 \cos\theta_1 + l_2 \cos(\theta_1 + \theta_2) \\
    ///   l_1 \sin\theta_1 + l_2 \sin(\theta_1 + \theta_2)
    /// \end{pmatrix}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `joint_angles` - Any joint angles $q = (\theta_1, \theta_2)$, such as a setpoint's.
    ///
    /// # Returns
    ///
    /// The end-effector position $p(q)$, in the units of the link lengths.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `joint_angles` contains a NaN or $\pm\infty$, or if
    /// $\theta_1 + \theta_2$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// let arm = TwoLinkArm::new(0.4, 0.3, Vector2::zeros())?;
    /// // Folded back on itself, the end effector sits l1 - l2 from the shoulder.
    /// let folded = arm.forward_kinematics(&Vector2::new(0.0, PI))?;
    /// assert!((folded - Vector2::new(0.1, 0.0)).norm() < 1e-12);
    /// assert_eq!(arm.forward_kinematics(&Vector2::new(f64::NAN, 0.0)), Err(GuidanceError::NonFinite));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn forward_kinematics(&self, joint_angles: &Vector2<T>) -> Result<Vector2<T>, GuidanceError> {
        let shoulder = joint_angles.x;
        let forearm_angle = shoulder + joint_angles.y;
        if !shoulder.is_finite() || !forearm_angle.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let (shoulder_sin, shoulder_cos) = shoulder.sin_cos();
        let (forearm_sin, forearm_cos) = forearm_angle.sin_cos();
        Ok(Vector2::new(
            self.upper_arm_length * shoulder_cos + self.forearm_length * forearm_cos,
            self.upper_arm_length * shoulder_sin + self.forearm_length * forearm_sin,
        ))
    }

    /// The current end-effector position.
    ///
    /// # Returns
    ///
    /// $p(q_k)$, the [forward kinematics](TwoLinkArm::forward_kinematics) of the current joint
    /// angles.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if $\theta_1 + \theta_2$ overflows, which takes joint angles
    /// near the largest float.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::FRAC_PI_2;
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::arm::TwoLinkArm;
    ///
    /// let arm = TwoLinkArm::new(0.4, 0.3, Vector2::new(FRAC_PI_2, 0.0))?;
    /// assert!((arm.end_effector()? - Vector2::new(0.0, 0.7)).norm() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn end_effector(&self) -> Result<Vector2<T>, GuidanceError> {
        self.forward_kinematics(self.joint_angles())
    }
}

#[cfg(test)]
mod tests {
    use super::TwoLinkArm;
    use core::f64::consts::{FRAC_PI_2, PI};
    use nalgebra::Vector2;
    use orientate::GuidanceError;

    #[test]
    fn forward_kinematics_matches_the_geometry() {
        let arm = TwoLinkArm::new(2.0, 1.0, Vector2::zeros()).unwrap();
        let cases = [
            (Vector2::new(0.0, 0.0), Vector2::new(3.0, 0.0)),
            (Vector2::new(FRAC_PI_2, 0.0), Vector2::new(0.0, 3.0)),
            (Vector2::new(0.0, FRAC_PI_2), Vector2::new(2.0, 1.0)),
            (Vector2::new(PI, PI), Vector2::new(-1.0, 0.0)),
            (Vector2::new(-FRAC_PI_2, -FRAC_PI_2), Vector2::new(-1.0, -2.0)),
        ];
        for (joint_angles, expected) in cases {
            let reached = arm.forward_kinematics(&joint_angles).unwrap();
            assert!(
                (reached - expected).norm() < 1e-12,
                "{joint_angles:?} reached {reached:?}"
            );
        }
        // The end effector always lies between l1 - l2 and l1 + l2 from the shoulder.
        for step in 0..=36_u8 {
            let elbow = f64::from(step) * PI / 18.0;
            let distance = arm.forward_kinematics(&Vector2::new(0.3, elbow)).unwrap().norm();
            let expected = (5.0 + 4.0 * elbow.cos()).sqrt(); // law of cosines
            assert!((distance - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_bad_geometry_and_angles() {
        let zero = Vector2::<f64>::zeros();
        let cases = [
            (TwoLinkArm::new(-1.0, 1.0, zero), GuidanceError::InvalidParameter),
            (TwoLinkArm::new(1.0, 0.0, zero), GuidanceError::InvalidParameter),
            (
                TwoLinkArm::new(f64::MAX, f64::MAX, zero),
                GuidanceError::InvalidParameter,
            ),
            (TwoLinkArm::new(f64::INFINITY, 1.0, zero), GuidanceError::NonFinite),
            (TwoLinkArm::new(1.0, f64::NAN, zero), GuidanceError::NonFinite),
            (
                TwoLinkArm::new(1.0, 1.0, Vector2::new(0.0, f64::NEG_INFINITY)),
                GuidanceError::NonFinite,
            ),
        ];
        for (result, expected) in cases {
            assert_eq!(result, Err(expected));
        }
        let huge = TwoLinkArm::new(1.0, 1.0, Vector2::new(f64::MAX, f64::MAX)).unwrap();
        assert_eq!(huge.end_effector(), Err(GuidanceError::NonFinite));
    }

    #[test]
    fn rejected_steps_leave_the_arm_unchanged() {
        let mut arm = TwoLinkArm::new(0.4, 0.3, Vector2::new(0.1, -0.2)).unwrap();
        arm.step(&Vector2::new(1.0, -1.0), 0.1).unwrap();
        let before = arm;
        for (acceleration, time_step, expected) in [
            (Vector2::new(f64::NAN, 0.0), 0.1, GuidanceError::NonFinite),
            (Vector2::zeros(), f64::INFINITY, GuidanceError::NonFinite),
            (Vector2::zeros(), -0.1, GuidanceError::InvalidParameter),
            (Vector2::new(f64::MAX, 0.0), f64::MAX, GuidanceError::NonFinite),
        ] {
            assert_eq!(arm.step(&acceleration, time_step), Err(expected));
            assert_eq!(arm, before);
        }
    }

    #[test]
    fn works_in_f32() {
        let mut arm = TwoLinkArm::new(0.4_f32, 0.3, Vector2::zeros()).unwrap();
        arm.step(&Vector2::new(0.0, 4.0), 0.5).unwrap();
        assert_eq!(arm.joint_angles(), &Vector2::new(0.0, 0.5));
        let reached = arm.end_effector().unwrap();
        let expected = Vector2::new(0.4 + 0.3 * 0.5_f32.cos(), 0.3 * 0.5_f32.sin());
        assert!((reached - expected).norm() < 1e-6);
    }
}
