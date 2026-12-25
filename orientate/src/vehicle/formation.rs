//! Formation and leader-follower guidance for planar vehicles.
//!
//! Computes the virtual-leader reference point and velocity for a single follower holding a fixed
//! body-frame offset $\delta = (\delta_{\text{along}}, \delta_{\text{across}})$ from a leader:
//!
//! ```math
//! \Delta = R(\psi_L)\,\delta, \qquad
//! p_{\text{ref}} = p_L + \Delta, \qquad
//! v_{\text{ref}} = v_L + \omega_L \begin{bmatrix} -\Delta_2 \\ \Delta_1 \end{bmatrix}
//! ```
//!
//! where $\delta_{\text{along}}$ is positive ahead of the leader, $\delta_{\text{across}}$ is
//! positive toward the leader's [`Turn::Positive`](crate::vehicle::Turn::Positive) normal, and
//! $\omega_L$ is the leader's turn rate.
//!
//! Two laws share this reference calculation:
//!
//! - [`LeaderFollower`]: outputs a [`Setpoint<Vector2<T>>`] with position, velocity feedforward
//!   plus proportional position correction, and centripetal acceleration feedforward for
//!   velocity- or position-controlled vehicles.
//! - [`CourseLeaderFollower`]: outputs a [`CourseSetpoint<T>`] for constant-speed vehicles
//!   such as a unicycle, using line-of-sight steering onto the virtual leader's track with
//!   turn-rate feedforward.
//!
//! # Examples
//!
//! Computing the reference for a wingman trailing 20 m behind and 15 m to the positive side of a
//! leader moving along the first axis:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate::vehicle::VehicleState;
//! use orientate::vehicle::formation::{FormationOffset, FormationState, LeaderFollower, LeaderState};
//! use orientate::Guidance;
//!
//! let leader = LeaderState::new(
//!     VehicleState::new(Vector2::new(100.0, 0.0), Vector2::new(10.0, 0.0)),
//!     0.0,
//!     0.0,
//! );
//! let follower = VehicleState::new(Vector2::new(80.0, 15.0), Vector2::new(10.0, 0.0));
//! let mut law = LeaderFollower::new(FormationOffset::new(-20.0, 15.0), 1.0)?;
//! let setpoint = law.update(&FormationState::new(follower, leader), 0.1)?;
//! assert!((setpoint.position - Vector2::new(80.0, 15.0)).norm() < 1e-12);
//! assert!((setpoint.velocity - Vector2::new(10.0, 0.0)).norm() < 1e-12);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, Vector2};

use crate::validate::{finite, positive};
use crate::vehicle::path::{CourseSetpoint, damped_quotient};
use crate::vehicle::{VehicleState, wrap_angle};
use crate::{Guidance, GuidanceError, Setpoint};

/// A follower's desired position offset in the leader's heading frame.
///
/// `along` is positive ahead of the leader; `across` is positive toward the leader's
/// [`Turn::Positive`](crate::vehicle::Turn::Positive) normal $(-\sin\psi_L, \cos\psi_L)$.
///
/// # Examples
///
/// ```
/// use orientate::vehicle::formation::FormationOffset;
///
/// let left_wing = FormationOffset::new(-20.0, 15.0);
/// assert!(left_wing.is_finite());
/// assert_eq!(left_wing.along, -20.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct FormationOffset<T: RealField + Copy> {
    /// Longitudinal offset ahead of the leader.
    pub along: T,
    /// Lateral offset toward the leader's positive-turn normal.
    pub across: T,
}

impl<T: RealField + Copy> FormationOffset<T> {
    /// Creates a formation offset.
    ///
    /// # Arguments
    ///
    /// * `along` - Offset along the leader's heading axis.
    /// * `across` - Offset along the leader's positive-turn normal.
    ///
    /// # Returns
    ///
    /// The offset, unchecked. Use [`FormationOffset::is_finite`] for untrusted inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::vehicle::formation::FormationOffset;
    ///
    /// let offset = FormationOffset::new(-10.0_f32, -10.0);
    /// assert_eq!(offset.across, -10.0);
    /// ```
    pub const fn new(along: T, across: T) -> Self {
        Self { along, across }
    }

    /// Checks that both offset components are finite.
    ///
    /// # Returns
    ///
    /// `true` if neither component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::vehicle::formation::FormationOffset;
    ///
    /// assert!(!FormationOffset::new(f64::NAN, 0.0).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.along.is_finite() && self.across.is_finite()
    }
}

/// The leader's planar state, heading and turn rate.
///
/// Plain data, like [`VehicleState`]. Fields are checked when a formation law reads them.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::formation::LeaderState;
///
/// let leader = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::new(5.0, 0.0)), 0.0, 0.1);
/// assert!(leader.is_finite());
/// assert_eq!(leader.turn_rate, 0.1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct LeaderState<T: RealField + Copy> {
    /// The leader's position and ground velocity.
    pub vehicle: VehicleState<T, 2>,
    /// The leader's heading $\psi_L$, in radians.
    pub heading: T,
    /// The leader's turn rate $\omega_L$, in rad/s (positive toward [`Turn::Positive`](crate::vehicle::Turn::Positive)).
    pub turn_rate: T,
}

impl<T: RealField + Copy> LeaderState<T> {
    /// Creates a leader state.
    ///
    /// # Arguments
    ///
    /// * `vehicle` - The leader's position and ground velocity.
    /// * `heading` - The leader's heading $\psi_L$, in radians.
    /// * `turn_rate` - The leader's turn rate $\omega_L$, in rad/s.
    ///
    /// # Returns
    ///
    /// The leader state, unchecked.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::formation::LeaderState;
    ///
    /// let state = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::zeros()), 0.5, 0.0);
    /// assert_eq!(state.heading, 0.5);
    /// ```
    pub const fn new(vehicle: VehicleState<T, 2>, heading: T, turn_rate: T) -> Self {
        Self {
            vehicle,
            heading,
            turn_rate,
        }
    }

    /// Checks that every field is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::formation::LeaderState;
    ///
    /// let bad = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::zeros()), 0.0, f64::INFINITY);
    /// assert!(!bad.is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.vehicle.is_finite() && self.heading.is_finite() && self.turn_rate.is_finite()
    }
}

/// The input read by formation guidance laws: follower and leader states.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::formation::{FormationState, LeaderState};
///
/// let follower = VehicleState::new(Vector2::zeros(), Vector2::zeros());
/// let leader = LeaderState::new(follower, 0.0, 0.0);
/// assert!(FormationState::new(follower, leader).is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct FormationState<T: RealField + Copy> {
    /// The follower's position and ground velocity.
    pub follower: VehicleState<T, 2>,
    /// The leader's position, ground velocity, heading and turn rate.
    pub leader: LeaderState<T>,
}

impl<T: RealField + Copy> FormationState<T> {
    /// Creates a formation state.
    ///
    /// # Arguments
    ///
    /// * `follower` - The follower's vehicle state.
    /// * `leader` - The leader's state.
    ///
    /// # Returns
    ///
    /// The combined state, unchecked.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::formation::{FormationState, LeaderState};
    ///
    /// let vehicle = VehicleState::new(Vector2::new(1.0, 2.0), Vector2::zeros());
    /// let state = FormationState::new(vehicle, LeaderState::new(vehicle, 0.0, 0.0));
    /// assert_eq!(state.follower.position.y, 2.0);
    /// ```
    pub const fn new(follower: VehicleState<T, 2>, leader: LeaderState<T>) -> Self {
        Self { follower, leader }
    }

    /// Checks that both follower and leader states are finite.
    ///
    /// # Returns
    ///
    /// `true` if no component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::formation::{FormationState, LeaderState};
    ///
    /// let bad = VehicleState::new(Vector2::new(f64::NAN, 0.0), Vector2::zeros());
    /// let leader = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::zeros()), 0.0, 0.0);
    /// assert!(!FormationState::new(bad, leader).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.follower.is_finite() && self.leader.is_finite()
    }
}

/// The virtual-leader target kinematics computed for a follower offset.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::formation::{FormationOffset, LeaderFollower, LeaderState};
///
/// let leader = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::new(10.0, 0.0)), 0.0, 0.5);
/// let law = LeaderFollower::new(FormationOffset::new(0.0, 10.0), 1.0)?;
/// let reference = law.reference(&leader)?;
/// assert!((reference.position - Vector2::new(0.0, 10.0)).norm() < 1e-12);
/// assert!((reference.velocity - Vector2::new(5.0, 0.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormationReference<T: RealField + Copy> {
    /// The virtual leader's position $p_{\text{ref}}$.
    pub position: Vector2<T>,
    /// The virtual leader's velocity $v_{\text{ref}}$.
    pub velocity: Vector2<T>,
    /// The virtual leader's centripetal acceleration $-\omega_L^2 \Delta$.
    pub acceleration: Vector2<T>,
    /// The virtual leader's course angle $\chi_{\text{ref}}$, in radians.
    pub course: T,
    /// The virtual leader's turn rate $\omega_L$, in rad/s.
    pub turn_rate: T,
}

/// Computes the virtual-leader reference kinematics for `offset` attached to `leader`.
fn compute_reference<T: RealField + Copy>(
    leader: &LeaderState<T>,
    offset: &FormationOffset<T>,
) -> Result<FormationReference<T>, GuidanceError> {
    if !leader.is_finite() || !offset.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    let cos_heading = leader.heading.cos();
    let sin_heading = leader.heading.sin();
    let rotated = Vector2::new(
        cos_heading * offset.along - sin_heading * offset.across,
        sin_heading * offset.along + cos_heading * offset.across,
    );
    let position = leader.vehicle.position + rotated;
    let tangential = Vector2::new(-rotated.y, rotated.x) * leader.turn_rate;
    let velocity = leader.vehicle.velocity + tangential;
    // -w^2 r, without forming w^2: it can overflow, and infinity times a zero offset is NaN.
    let acceleration = Vector2::new(-tangential.y, tangential.x) * leader.turn_rate;
    if !position.iter().all(ComplexField::is_finite)
        || !velocity.iter().all(ComplexField::is_finite)
        || !acceleration.iter().all(ComplexField::is_finite)
    {
        return Err(GuidanceError::NonFinite);
    }
    let course = if velocity.amax() > T::zero() {
        wrap_angle(velocity.y.atan2(velocity.x))
    } else {
        wrap_angle(leader.heading)
    };
    Ok(FormationReference {
        position,
        velocity,
        acceleration,
        course,
        turn_rate: leader.turn_rate,
    })
}

/// Leader-follower guidance producing a position, velocity and acceleration [`Setpoint`].
///
/// Tracks the virtual-leader slot with velocity feedforward plus proportional position
/// correction, optionally capped at `max_speed`:
///
/// ```math
/// v_d = \operatorname{sat}_{v_{\max}}\!\left( v_{\text{ref}} + k_p (p_{\text{ref}} - p_F) \right),
/// \qquad a_d = -\omega_L^2 \Delta
/// ```
///
/// Stateless: `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::formation::{FormationOffset, FormationState, LeaderFollower, LeaderState};
/// use orientate::{Guidance, GuidanceError};
///
/// let leader = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::new(4.0, 0.0)), 0.0, 0.0);
/// let follower = VehicleState::new(Vector2::new(-2.0, 0.0), Vector2::zeros());
/// let mut law = LeaderFollower::new(FormationOffset::new(0.0, 0.0), 1.5)?;
/// let setpoint = law.update(&FormationState::new(follower, leader), 0.1)?;
/// assert!((setpoint.velocity - Vector2::new(7.0, 0.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaderFollower<T: RealField + Copy> {
    offset: FormationOffset<T>,
    position_gain: T,
    max_speed: Option<T>,
}

impl<T: RealField + Copy> LeaderFollower<T> {
    /// Creates a leader-follower law with no speed limit.
    ///
    /// # Arguments
    ///
    /// * `offset` - Desired follower offset in the leader's heading frame.
    /// * `position_gain` - Proportional position-error gain $k_p > 0$, in 1/s.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `position_gain` is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{FormationOffset, LeaderFollower};
    ///
    /// assert_eq!(LeaderFollower::new(FormationOffset::new(0.0, 5.0), 0.0), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(offset: FormationOffset<T>, position_gain: T) -> Result<Self, GuidanceError> {
        if !offset.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        Ok(Self {
            offset,
            position_gain: positive(position_gain)?,
            max_speed: None,
        })
    }

    /// Creates a leader-follower law with a commanded-speed limit.
    ///
    /// # Arguments
    ///
    /// * `offset` - Desired follower offset in the leader's heading frame.
    /// * `position_gain` - Proportional position-error gain $k_p > 0$, in 1/s.
    /// * `max_speed` - Maximum commanded speed $v_{\max} > 0$.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `position_gain` or `max_speed` is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{FormationOffset, LeaderFollower};
    ///
    /// let law = LeaderFollower::with_max_speed(FormationOffset::new(-5.0, 5.0), 1.0, 12.0)?;
    /// assert_eq!(law.max_speed(), Some(12.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn with_max_speed(offset: FormationOffset<T>, position_gain: T, max_speed: T) -> Result<Self, GuidanceError> {
        if !offset.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        Ok(Self {
            offset,
            position_gain: positive(position_gain)?,
            max_speed: Some(positive(max_speed)?),
        })
    }

    /// The configured formation offset.
    ///
    /// # Returns
    ///
    /// The offset in the leader's heading frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{FormationOffset, LeaderFollower};
    ///
    /// let offset = FormationOffset::new(-10.0, 5.0);
    /// assert_eq!(LeaderFollower::new(offset, 1.0)?.offset(), &offset);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn offset(&self) -> &FormationOffset<T> {
        &self.offset
    }

    /// The proportional position-error gain.
    ///
    /// # Returns
    ///
    /// The gain $k_p$, in 1/s.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{FormationOffset, LeaderFollower};
    ///
    /// assert_eq!(LeaderFollower::new(FormationOffset::new(0.0, 5.0), 2.0)?.position_gain(), 2.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn position_gain(&self) -> T {
        self.position_gain
    }

    /// The optional speed limit on the commanded velocity.
    ///
    /// # Returns
    ///
    /// `Some(max_speed)` if configured, or `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{FormationOffset, LeaderFollower};
    ///
    /// assert_eq!(LeaderFollower::new(FormationOffset::new(0.0, 5.0), 1.0)?.max_speed(), None);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_speed(&self) -> Option<T> {
        self.max_speed
    }

    /// Computes the virtual-leader reference for a given leader state.
    ///
    /// # Arguments
    ///
    /// * `leader` - The leader's state.
    ///
    /// # Returns
    ///
    /// The virtual-leader [`FormationReference`].
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the leader state or any intermediate is non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::formation::{FormationOffset, LeaderFollower, LeaderState};
    ///
    /// let leader = LeaderState::new(VehicleState::new(Vector2::new(10.0, 0.0), Vector2::zeros()), 0.0, 0.0);
    /// let law = LeaderFollower::new(FormationOffset::new(-5.0, 2.0), 1.0)?;
    /// assert_eq!(law.reference(&leader)?.position, Vector2::new(5.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn reference(&self, leader: &LeaderState<T>) -> Result<FormationReference<T>, GuidanceError> {
        compute_reference(leader, &self.offset)
    }
}

impl<T: RealField + Copy> Guidance for LeaderFollower<T> {
    type Scalar = T;
    type State = FormationState<T>;
    type Setpoint = Setpoint<Vector2<T>>;

    fn update(&mut self, state: &FormationState<T>, time_step: T) -> Result<Setpoint<Vector2<T>>, GuidanceError> {
        positive(time_step)?;
        if !state.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let reference = compute_reference(&state.leader, &self.offset)?;
        let raw_velocity = reference.velocity + (reference.position - state.follower.position) * self.position_gain;
        if !raw_velocity.iter().all(ComplexField::is_finite) {
            return Err(GuidanceError::NonFinite);
        }
        let velocity = if let Some(limit) = self.max_speed {
            clamp_norm(&raw_velocity, limit)?
        } else {
            raw_velocity
        };
        Ok(Setpoint::new(reference.position, velocity, reference.acceleration))
    }

    fn reset(&mut self) {}
}

/// Leader-follower guidance producing a [`CourseSetpoint`] for constant-speed vehicles.
///
/// Steers onto the virtual leader's track using lookahead line-of-sight with turn-rate
/// feedforward:
///
/// ```math
/// e = (p_F - p_{\text{ref}}) \cdot \hat{n}_{\text{ref}}, \qquad
/// \chi_d = \chi_{\text{ref}} - \arctan\!\left( \frac{e}{\Delta} \right), \qquad
/// \dot{\chi}_d = \omega_L - \frac{\Delta\,\dot{e}}{e^2 + \Delta^2}
/// ```
///
/// The lane normal turns with the leader, so the error rate has a rotating-frame term:
///
/// ```math
/// \dot{e} = (v_F - v_{\text{ref}}) \cdot \hat{n}_{\text{ref}}
///   - \omega_L \, (p_F - p_{\text{ref}}) \cdot \hat{t}_{\text{ref}}
/// ```
///
/// When the virtual leader is stationary ($v_{\text{ref}} = 0$), steers directly toward
/// $p_{\text{ref}}$ with zero course rate. Stateless: `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset, FormationState, LeaderState};
/// use orientate::{Guidance, GuidanceError};
///
/// let leader = LeaderState::new(VehicleState::new(Vector2::new(100.0, 0.0), Vector2::new(5.0, 0.0)), 0.0, 0.0);
/// // Follower sits 20 m to the positive side of its slot: steer -45 degrees back onto it.
/// let follower = VehicleState::new(Vector2::new(80.0, 35.0), Vector2::new(5.0, 0.0));
/// let mut law = CourseLeaderFollower::new(FormationOffset::new(-20.0, 15.0), 20.0)?;
/// let setpoint = law.update(&FormationState::new(follower, leader), 0.1)?;
/// assert!((setpoint.course + core::f64::consts::FRAC_PI_4).abs() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CourseLeaderFollower<T: RealField + Copy> {
    offset: FormationOffset<T>,
    lookahead: T,
}

impl<T: RealField + Copy> CourseLeaderFollower<T> {
    /// Creates a course-based leader-follower law.
    ///
    /// # Arguments
    ///
    /// * `offset` - Desired follower offset in the leader's heading frame.
    /// * `lookahead` - Lookahead distance $\Delta > 0$ for lateral convergence.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `lookahead` is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset};
    ///
    /// assert_eq!(
    ///     CourseLeaderFollower::new(FormationOffset::new(0.0, 10.0), -5.0),
    ///     Err(GuidanceError::InvalidParameter)
    /// );
    /// ```
    pub fn new(offset: FormationOffset<T>, lookahead: T) -> Result<Self, GuidanceError> {
        if !offset.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        Ok(Self {
            offset,
            lookahead: positive(lookahead)?,
        })
    }

    /// The configured formation offset.
    ///
    /// # Returns
    ///
    /// The offset in the leader's heading frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset};
    ///
    /// let offset = FormationOffset::new(-20.0, -15.0);
    /// assert_eq!(CourseLeaderFollower::new(offset, 20.0)?.offset(), &offset);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn offset(&self) -> &FormationOffset<T> {
        &self.offset
    }

    /// The lookahead distance.
    ///
    /// # Returns
    ///
    /// The lookahead $\Delta > 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset};
    ///
    /// assert_eq!(CourseLeaderFollower::new(FormationOffset::new(0.0, 10.0), 25.0)?.lookahead(), 25.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn lookahead(&self) -> T {
        self.lookahead
    }

    /// Computes the virtual-leader reference for a given leader state.
    ///
    /// # Arguments
    ///
    /// * `leader` - The leader's state.
    ///
    /// # Returns
    ///
    /// The virtual-leader [`FormationReference`].
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the leader state or any intermediate is non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset, LeaderState};
    ///
    /// let leader = LeaderState::new(VehicleState::new(Vector2::zeros(), Vector2::new(5.0, 0.0)), 0.0, 0.0);
    /// let law = CourseLeaderFollower::new(FormationOffset::new(-10.0, 0.0), 20.0)?;
    /// assert_eq!(law.reference(&leader)?.position, Vector2::new(-10.0, 0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn reference(&self, leader: &LeaderState<T>) -> Result<FormationReference<T>, GuidanceError> {
        compute_reference(leader, &self.offset)
    }
}

impl<T: RealField + Copy> Guidance for CourseLeaderFollower<T> {
    type Scalar = T;
    type State = FormationState<T>;
    type Setpoint = CourseSetpoint<T>;

    fn update(&mut self, state: &FormationState<T>, time_step: T) -> Result<CourseSetpoint<T>, GuidanceError> {
        positive(time_step)?;
        if !state.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let reference = compute_reference(&state.leader, &self.offset)?;
        if reference.velocity.amax() == T::zero() {
            let raw_to_slot = reference.position - state.follower.position;
            let to_slot = if raw_to_slot.iter().all(ComplexField::is_finite) {
                raw_to_slot
            } else {
                let two = T::one() + T::one();
                reference.position.unscale(two) - state.follower.position.unscale(two)
            };
            let course = if to_slot.amax() > T::zero() {
                wrap_angle(to_slot.y.atan2(to_slot.x))
            } else {
                reference.course
            };
            return checked_course(course, T::zero());
        }
        let normal = Vector2::new(-reference.course.sin(), reference.course.cos());
        let cross_track_error = finite((state.follower.position - reference.position).dot(&normal))?;
        // The normal turns with the leader, so e' = (v - v_ref) . n - w (p - p_ref) . t.
        let tangent = Vector2::new(normal.y, -normal.x);
        let along_track_error = finite((state.follower.position - reference.position).dot(&tangent))?;
        let cross_track_rate = finite(
            (state.follower.velocity - reference.velocity).dot(&normal) - reference.turn_rate * along_track_error,
        )?;
        let ratio = cross_track_error / self.lookahead;
        let course = reference.course - ratio.atan();
        let course_rate = reference.turn_rate - damped_quotient(cross_track_rate, cross_track_error, self.lookahead);
        checked_course(course, course_rate)
    }

    fn reset(&mut self) {}
}

/// Clamps `vector` in Euclidean norm to `limit`, without overflowing on large components.
fn clamp_norm<T: RealField + Copy>(vector: &Vector2<T>, limit: T) -> Result<Vector2<T>, GuidanceError> {
    let peak = vector.amax();
    if peak == T::zero() {
        return Ok(Vector2::zeros());
    }
    let scaled = vector.unscale(peak);
    let scaled_norm = scaled.norm();
    let clamped = if peak * scaled_norm <= limit {
        *vector
    } else {
        scaled * (limit / scaled_norm)
    };
    if clamped.iter().all(ComplexField::is_finite) {
        Ok(clamped)
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Checks finiteness of `course` and `course_rate` and wraps `course` into $(-\pi, \pi]$.
fn checked_course<T: RealField + Copy>(course: T, course_rate: T) -> Result<CourseSetpoint<T>, GuidanceError> {
    let setpoint = CourseSetpoint::new(wrap_angle(finite(course)?), finite(course_rate)?);
    if setpoint.is_finite() {
        Ok(setpoint)
    } else {
        Err(GuidanceError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::{CourseLeaderFollower, FormationOffset, FormationState, LeaderFollower, LeaderState};
    use crate::vehicle::VehicleState;
    use crate::{Guidance, GuidanceError};
    use core::f64::consts::FRAC_PI_2;
    use nalgebra::Vector2;

    #[test]
    fn reference_rotates_offset_and_adds_rigid_body_velocity() {
        // Leader heading +y at (10, 20), moving (0, 10), turning positively at 0.5 rad/s.
        let leader = LeaderState::new(
            VehicleState::new(Vector2::new(10.0, 20.0), Vector2::new(0.0, 10.0)),
            FRAC_PI_2,
            0.5,
        );
        // Offset 0 ahead, +4 to the positive-turn normal (-1, 0) => world offset (-4, 0).
        let law = LeaderFollower::new(FormationOffset::new(0.0, 4.0), 1.0).unwrap();
        let reference = law.reference(&leader).unwrap();
        assert!((reference.position - Vector2::new(6.0, 20.0)).norm() < 1e-12);
        // Rigid-body velocity: v_L + omega x r = (0, 10) + 0.5 * (0, -4) = (0, 8).
        assert!((reference.velocity - Vector2::new(0.0, 8.0)).norm() < 1e-12);
        // Centripetal accel: -omega^2 * r = -0.25 * (-4, 0) = (1, 0).
        assert!((reference.acceleration - Vector2::new(1.0, 0.0)).norm() < 1e-12);
        assert!((reference.course - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn leader_follower_clamps_speed_and_rejects_bad_inputs() {
        let leader = LeaderState::new(VehicleState::new(Vector2::new(100.0, 0.0), Vector2::zeros()), 0.0, 0.0);
        let follower = VehicleState::new(Vector2::zeros(), Vector2::zeros());
        let mut law = LeaderFollower::<f64>::with_max_speed(FormationOffset::new(0.0, 0.0), 2.0, 5.0).unwrap();
        let setpoint = law.update(&FormationState::new(follower, leader), 0.1).unwrap();
        assert!((setpoint.velocity.norm() - 5.0).abs() < 1e-12);
        assert_eq!(law.max_speed(), Some(5.0));
        assert_eq!(
            law.update(&FormationState::new(follower, leader), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        let bad = FormationState::new(VehicleState::new(Vector2::new(f64::NAN, 0.0), Vector2::zeros()), leader);
        assert_eq!(law.update(&bad, 0.1), Err(GuidanceError::NonFinite));
        law.reset();
    }

    #[test]
    fn course_leader_follower_handles_stationary_leader_and_invalid_inputs() {
        let leader = LeaderState::new(VehicleState::new(Vector2::new(0.0, 10.0), Vector2::zeros()), 0.0, 0.0);
        let follower = VehicleState::new(Vector2::zeros(), Vector2::new(1.0, 0.0));
        let mut law = CourseLeaderFollower::<f64>::new(FormationOffset::new(0.0, 0.0), 10.0).unwrap();
        let setpoint = law.update(&FormationState::new(follower, leader), 0.1).unwrap();
        assert!((setpoint.course - FRAC_PI_2).abs() < 1e-12);
        assert_eq!(setpoint.course_rate, 0.0);
        assert_eq!(
            CourseLeaderFollower::new(FormationOffset::new(f64::INFINITY, 0.0), 10.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            CourseLeaderFollower::new(FormationOffset::new(0.0, 0.0), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        law.reset();
    }
}
