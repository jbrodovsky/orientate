//! Proportional navigation and terminal-angle guidance for intercept and homing.
//!
//! Commands an acceleration proportional to the closing speed $V_c$ and the line-of-sight rate
//! $\dot{\hat{u}}$, with navigation constant $N$ (typically 3 to 5):
//!
//! ```math
//! a_c = N V_c \dot{\hat{u}}
//! ```
//!
//! - [`PureProportionalNavigation`]: acceleration normal to the pursuer's velocity
//!   ([#17](https://github.com/jbrodovsky/orientate/issues/17))
//! - [`TrueProportionalNavigation`]: acceleration normal to the line of sight
//!   ([#17](https://github.com/jbrodovsky/orientate/issues/17))
//! - [`AugmentedProportionalNavigation`]: adds the target's acceleration for a maneuvering
//!   target, over either true or pure PN ([#18](https://github.com/jbrodovsky/orientate/issues/18))
//! - [`TerminalAngleGuidance`]: optimal guidance that also meets a terminal approach direction
//!   ([#27](https://github.com/jbrodovsky/orientate/issues/27))
//!
//! # Examples
//!
//! True proportional navigation steering a pursuer onto a crossing target:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::vehicle::VehicleState;
//! use orientate::vehicle::pronav::{Engagement, TrueProportionalNavigation};
//! use orientate::{Guidance, GuidanceError};
//!
//! let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(300.0, 0.0));
//! let target = VehicleState::new(Vector2::new(5000.0, 1000.0), Vector2::new(-200.0, 0.0));
//! let engagement = Engagement::new(pursuer, target, Vector2::zeros());
//! let mut law = TrueProportionalNavigation::<f64, 2>::new(4.0, 100.0)?;
//! let command = law.update(&engagement, 0.01)?;
//! assert!(command.acceleration.norm() <= 100.0);
//! let unit_los = (target.position - pursuer.position).normalize();
//! assert!(command.acceleration.dot(&unit_los).abs() < 1e-12);
//! # Ok::<(), GuidanceError>(())
//! ```

// Law implementations replace the former placeholder scaffolding.

use core::marker::PhantomData;

use nalgebra::{ComplexField, RealField, SVector};

use crate::time_scaling::constant;
use crate::validate::{finite_vector, positive};
use crate::vehicle::VehicleState;
use crate::{Guidance, GuidanceError};

/// A pursuer and a target, the state a homing law reads each step.
///
/// Plain data, like [`VehicleState`]: the fields are public and nothing is checked until a law
/// reads it. All three vectors are in the same frame. Set `target_acceleration` to zero when the
/// target is not maneuvering or its acceleration is not estimated.
///
/// Provisional: the final state type for the homing laws is still to be designed.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::Engagement;
///
/// let pursuer = VehicleState::new(Vector3::zeros(), Vector3::new(300.0, 0.0, 0.0));
/// let target = VehicleState::new(Vector3::new(4000.0, 0.0, 500.0), Vector3::zeros());
/// let engagement = Engagement::new(pursuer, target, Vector3::zeros());
/// assert_eq!(engagement.target.position.z, 500.0);
/// assert!(engagement.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Engagement<T: RealField + Copy, const N: usize> {
    /// The vehicle doing the homing.
    pub pursuer: VehicleState<T, N>,
    /// The vehicle or point being homed on.
    pub target: VehicleState<T, N>,
    /// The target's acceleration, used by [`AugmentedProportionalNavigation`].
    pub target_acceleration: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> Engagement<T, N> {
    /// Creates an engagement from its parts, unchecked.
    ///
    /// # Arguments
    ///
    /// * `pursuer` - The pursuer's position and ground velocity.
    /// * `target` - The target's position and ground velocity.
    /// * `target_acceleration` - The target's acceleration, zero if unknown.
    ///
    /// # Returns
    ///
    /// The engagement.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::pronav::Engagement;
    ///
    /// let still = VehicleState::new(Vector2::new(1.0, 2.0), Vector2::zeros());
    /// let engagement = Engagement::new(still, still, Vector2::new(0.0, 9.81));
    /// assert_eq!(engagement.target_acceleration.y, 9.81);
    /// ```
    pub const fn new(
        pursuer: VehicleState<T, N>,
        target: VehicleState<T, N>,
        target_acceleration: SVector<T, N>,
    ) -> Self {
        Self {
            pursuer,
            target,
            target_acceleration,
        }
    }

    /// Whether every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no position, velocity or acceleration component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::VehicleState;
    /// use orientate::vehicle::pronav::Engagement;
    ///
    /// let still = VehicleState::new(Vector2::new(1.0, 2.0), Vector2::zeros());
    /// assert!(Engagement::new(still, still, Vector2::zeros()).is_finite());
    /// assert!(!Engagement::new(still, still, Vector2::new(f64::NAN, 0.0)).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.pursuer.is_finite()
            && self.target.is_finite()
            && self.target_acceleration.iter().all(ComplexField::is_finite)
    }
}

/// An acceleration command, what a homing law outputs.
///
/// Plain data, in the frame of the [`Engagement`]. Provisional, like the laws that return it.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::pronav::AccelerationSetpoint;
///
/// let setpoint = AccelerationSetpoint::new(Vector2::new(0.0, 20.0));
/// assert_eq!(setpoint.acceleration.y, 20.0);
/// assert!(setpoint.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct AccelerationSetpoint<T: RealField + Copy, const N: usize> {
    /// The commanded acceleration, in the units of the position per second squared.
    pub acceleration: SVector<T, N>,
}

impl<T: RealField + Copy, const N: usize> AccelerationSetpoint<T, N> {
    /// Creates an acceleration command, unchecked.
    ///
    /// # Arguments
    ///
    /// * `acceleration` - The commanded acceleration.
    ///
    /// # Returns
    ///
    /// The setpoint.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use orientate::vehicle::pronav::AccelerationSetpoint;
    ///
    /// let setpoint = AccelerationSetpoint::new(Vector3::new(1.0, 2.0, 3.0));
    /// assert_eq!(setpoint.acceleration.z, 3.0);
    /// ```
    pub const fn new(acceleration: SVector<T, N>) -> Self {
        Self { acceleration }
    }

    /// Whether every component is finite.
    ///
    /// # Returns
    ///
    /// `true` if no component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::pronav::AccelerationSetpoint;
    ///
    /// assert!(!AccelerationSetpoint::new(Vector2::new(f64::INFINITY, 0.0)).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.acceleration.iter().all(ComplexField::is_finite)
    }
}

/// The gains shared by the PN placeholders, checked once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NavigationGains<T: RealField + Copy> {
    navigation_constant: T,
    max_acceleration: T,
}

impl<T: RealField + Copy> NavigationGains<T> {
    fn new(navigation_constant: T, max_acceleration: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            navigation_constant: positive(navigation_constant)?,
            max_acceleration: positive(max_acceleration)?,
        })
    }
}

/// Line-of-sight kinematics extracted from a validated closing [`Engagement`].
struct EngagementKinematics<T: RealField + Copy, const N: usize> {
    unit_los: SVector<T, N>,
    range: T,
    closing_speed: T,
    los_rate: SVector<T, N>,
    los_normal_velocity: SVector<T, N>,
}

/// Validates `state` and `time_step`, then extracts closing LOS kinematics.
///
/// Returns `Ok(None)` when the range is zero or the target is not closing ($V_c \le 0$).
fn engagement_kinematics<T: RealField + Copy, const N: usize>(
    state: &Engagement<T, N>,
    time_step: T,
) -> Result<Option<EngagementKinematics<T, N>>, GuidanceError> {
    positive(time_step)?;
    if !state.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    let relative_position = state.target.position - state.pursuer.position;
    let relative_position = if relative_position.iter().all(ComplexField::is_finite) {
        relative_position
    } else {
        return Err(GuidanceError::NonFinite);
    };
    let Some((unit_los, range)) = normalize_with_norm(&relative_position)? else {
        return Ok(None);
    };
    let relative_velocity = state.target.velocity - state.pursuer.velocity;
    finite_vector(&relative_velocity)?;
    let closing_speed = -relative_velocity.dot(&unit_los);
    if !closing_speed.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    if closing_speed <= T::zero() {
        return Ok(None);
    }
    let los_normal_velocity = relative_velocity + unit_los * closing_speed;
    finite_vector(&los_normal_velocity)?;
    let los_rate = los_normal_velocity.unscale(range);
    Ok(Some(EngagementKinematics {
        unit_los,
        range,
        closing_speed,
        los_rate,
        los_normal_velocity,
    }))
}

/// Returns `(unit_vector, norm)`, or `Ok(None)` for the zero vector, without overflowing on
/// large or subnormal components.
fn normalize_with_norm<T: RealField + Copy, const N: usize>(
    vector: &SVector<T, N>,
) -> Result<Option<(SVector<T, N>, T)>, GuidanceError> {
    let peak = vector.amax();
    if peak == T::zero() {
        return Ok(None);
    }
    let scaled = vector.unscale(peak);
    let scaled_norm = scaled.norm();
    let norm = peak * scaled_norm;
    if !norm.is_finite() || !scaled_norm.is_finite() || scaled_norm == T::zero() {
        return Err(GuidanceError::NonFinite);
    }
    let unit = scaled.unscale(scaled_norm);
    finite_vector(&unit)?;
    Ok(Some((unit, norm)))
}

/// Clamps `command` in Euclidean norm to `max_acceleration`, without overflowing on large
/// components.
fn saturate_acceleration<T: RealField + Copy, const N: usize>(
    command: &SVector<T, N>,
    max_acceleration: T,
) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
    let peak = command.amax();
    if peak == T::zero() {
        return Ok(AccelerationSetpoint::new(SVector::zeros()));
    }
    if !peak.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    let scaled = command.unscale(peak);
    let scaled_norm = scaled.norm();
    let magnitude = peak * scaled_norm;
    let acceleration = if magnitude <= max_acceleration {
        *command
    } else {
        scaled * (max_acceleration / scaled_norm)
    };
    finite_vector(&acceleration)?;
    Ok(AccelerationSetpoint::new(acceleration))
}

/// Computes the pure PN acceleration vector normal to the pursuer's velocity, or `None` when it
/// overflows: it then lies along [`pure_pn_direction`] and exceeds any finite limit.
fn pure_pn_command<T: RealField + Copy, const N: usize>(
    kinematics: &EngagementKinematics<T, N>,
    pursuer_velocity: &SVector<T, N>,
    navigation_constant: T,
) -> Option<SVector<T, N>> {
    // Without the second test an overflowing factor would meet the zero rate and give NaN.
    if pursuer_velocity.amax() == T::zero() || kinematics.los_normal_velocity.amax() == T::zero() {
        return Some(SVector::zeros());
    }
    // Near zero range `los_rate` overflows, and so does everything built on it.
    let term = kinematics.los_rate * kinematics.unit_los.dot(pursuer_velocity)
        - kinematics.unit_los * kinematics.los_rate.dot(pursuer_velocity);
    finite_or_none(term.scale(navigation_constant))
}

/// The direction of the pure PN command, formed from scaled velocities so that it cannot
/// overflow.
fn pure_pn_direction<T: RealField + Copy, const N: usize>(
    kinematics: &EngagementKinematics<T, N>,
    pursuer_velocity: &SVector<T, N>,
) -> SVector<T, N> {
    let normal = scaled_to_unit_peak(&kinematics.los_normal_velocity);
    let velocity = scaled_to_unit_peak(pursuer_velocity);
    normal * kinematics.unit_los.dot(&velocity) - kinematics.unit_los * normal.dot(&velocity)
}

/// Computes the true PN acceleration vector normal to the line of sight, or `None` when it
/// overflows: it then lies along `los_normal_velocity` and exceeds any finite limit.
fn true_pn_command<T: RealField + Copy, const N: usize>(
    kinematics: &EngagementKinematics<T, N>,
    navigation_constant: T,
) -> Option<SVector<T, N>> {
    // On a collision course the command is zero, even if the gain below overflows.
    if kinematics.los_normal_velocity.amax() == T::zero() {
        return Some(SVector::zeros());
    }
    finite_or_none(
        kinematics
            .los_rate
            .scale(navigation_constant * kinematics.closing_speed),
    )
}

/// `vector` if every component is finite.
fn finite_or_none<T: RealField + Copy, const N: usize>(vector: SVector<T, N>) -> Option<SVector<T, N>> {
    vector.iter().all(ComplexField::is_finite).then_some(vector)
}

/// `vector` divided by its largest magnitude, or `vector` itself if it is zero.
fn scaled_to_unit_peak<T: RealField + Copy, const N: usize>(vector: &SVector<T, N>) -> SVector<T, N> {
    let peak = vector.amax();
    if peak == T::zero() {
        *vector
    } else {
        vector.unscale(peak)
    }
}

/// Returns the unit vector along `vector`, or `Ok(None)` for the zero vector, without requiring
/// the Euclidean norm of `vector` to be finite.
fn unit_direction<T: RealField + Copy, const N: usize>(
    vector: &SVector<T, N>,
) -> Result<Option<SVector<T, N>>, GuidanceError> {
    let peak = vector.amax();
    if peak == T::zero() {
        return Ok(None);
    }
    if !peak.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    let scaled = vector.unscale(peak);
    let scaled_norm = scaled.norm();
    if !scaled_norm.is_finite() || scaled_norm == T::zero() {
        return Err(GuidanceError::NonFinite);
    }
    let unit = scaled.unscale(scaled_norm);
    finite_vector(&unit)?;
    Ok(Some(unit))
}

/// Projects `vector` orthogonal to `unit_axis` in scaled form, returning `(projected, peak)`
/// where the unscaled projection is `projected * peak`.
fn project_orthogonal<T: RealField + Copy, const N: usize>(
    vector: &SVector<T, N>,
    unit_axis: &SVector<T, N>,
) -> (SVector<T, N>, T) {
    let peak = vector.amax();
    if peak == T::zero() {
        return (SVector::zeros(), T::zero());
    }
    let scaled = vector.unscale(peak);
    let projected = scaled - unit_axis * scaled.dot(unit_axis);
    let reorthogonalized = projected - unit_axis * projected.dot(unit_axis);
    let tolerance = constant::<T>(8.0) * T::default_epsilon();
    let projected_peak = projected.amax();
    if projected_peak <= tolerance && reorthogonalized.amax() <= tolerance * projected_peak {
        (SVector::zeros(), T::zero())
    } else {
        (reorthogonalized, peak)
    }
}

/// Multiplies three non-negative factors, returning `None` if the product overflows.
fn checked_product3<T: RealField + Copy>(first: T, second: T, third: T) -> Option<T> {
    if first == T::zero() || second == T::zero() || third == T::zero() {
        return Some(T::zero());
    }
    let (low, mid) = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    let (low, mid, high) = if mid <= third {
        (low, mid, third)
    } else if low <= third {
        (low, third, mid)
    } else {
        (third, low, mid)
    };
    let partial = low * high;
    if !partial.is_finite() {
        return None;
    }
    let product = partial * mid;
    product.is_finite().then_some(product)
}

/// Adds `gain * peak * projected` to a PN `command` before any saturation, so that neither term
/// is clamped while the other can still cancel it.
///
/// A term that overflows dominates the finite one, and the result is saturated along it. That
/// direction is the direction of `projected`, so `gain` must be positive.
fn augment_scaled<T: RealField + Copy, const N: usize>(
    command: SVector<T, N>,
    projected: &SVector<T, N>,
    peak: T,
    gain: T,
    max_acceleration: T,
) -> Result<SVector<T, N>, GuidanceError> {
    let projected_peak = projected.amax();
    if peak == T::zero() || projected_peak == T::zero() {
        return Ok(command);
    }
    let direction = projected.unscale(projected_peak);
    if let Some(factor) = checked_product3(peak, projected_peak, gain) {
        let term = direction.scale(factor);
        return finite_or_none(command + term).map_or_else(
            || {
                let half = constant::<T>(0.5);
                saturate_direction(&(command * half + term * half), max_acceleration)
            },
            Ok,
        );
    }
    let max_factor = peak.max(projected_peak).max(gain);
    let remaining_product = if peak >= projected_peak && peak >= gain {
        projected_peak * gain
    } else if projected_peak >= gain {
        peak * gain
    } else {
        peak * projected_peak
    };
    if !remaining_product.is_finite() {
        return saturate_direction(&direction, max_acceleration);
    }
    let scaled_command = command.unscale(max_factor);
    let scaled_term = direction.scale(remaining_product);
    let combined = finite_or_none(scaled_command + scaled_term).unwrap_or_else(|| {
        let half = constant::<T>(0.5);
        scaled_command * half + scaled_term * half
    });
    saturate_direction(&combined, max_acceleration)
}

/// Returns a vector of length `max_acceleration` along `direction`, or zero if `direction` is
/// zero.
fn saturate_direction<T: RealField + Copy, const N: usize>(
    direction: &SVector<T, N>,
    max_acceleration: T,
) -> Result<SVector<T, N>, GuidanceError> {
    let peak = direction.amax();
    if peak == T::zero() {
        return Ok(SVector::zeros());
    }
    if !peak.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    let scaled = direction.unscale(peak);
    let scaled_norm = scaled.norm();
    let saturated = scaled * (max_acceleration / scaled_norm);
    finite_vector(&saturated)?;
    Ok(saturated)
}

/// Picks a deterministic unit vector orthogonal to unit vector `axis` in any dimension $N \ge 2$.
fn orthogonal_unit<T: RealField + Copy, const N: usize>(axis: &SVector<T, N>) -> SVector<T, N> {
    let mut least_index = 0;
    let mut least_magnitude = T::one();
    for (index, component) in axis.iter().enumerate() {
        let magnitude = component.abs();
        if magnitude < least_magnitude {
            least_magnitude = magnitude;
            least_index = index;
        }
    }
    let mut basis = SVector::<T, N>::zeros();
    if let Some(slot) = basis.get_mut(least_index) {
        *slot = T::one();
    }
    let projected = basis - axis * basis.dot(axis);
    let norm = projected.norm();
    if norm > T::zero() && norm.is_finite() {
        projected.unscale(norm)
    } else {
        SVector::zeros()
    }
}

/// Pure proportional navigation ([#17](https://github.com/jbrodovsky/orientate/issues/17)).
///
/// Commands an acceleration normal to the pursuer's velocity $v_P$, proportional to the
/// line-of-sight rotation rate and saturated in norm at $a_{\max}$:
///
/// ```math
/// a_c = \operatorname{sat}_{a_{\max}}\!\left(
///   N \left[ (\hat{u} \cdot v_P)\,\dot{\hat{u}} - (\dot{\hat{u}} \cdot v_P)\,\hat{u} \right]
/// \right)
/// ```
///
/// where $\hat{u} = (p_T - p_P) / \lVert p_T - p_P \rVert$ is the unit line of sight and
/// $\dot{\hat{u}} = (v_r + V_c \hat{u}) / R$ is its rate of change. In 3D this equals
/// $N \mathbf{\Omega} \times v_P$. Returns zero when range is zero, closing speed $V_c \le 0$,
/// or the pursuer is stationary. Stateless: `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{Engagement, PureProportionalNavigation};
/// use orientate::{Guidance, GuidanceError};
///
/// let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(300.0, 0.0));
/// let target = VehicleState::new(Vector2::new(5000.0, 0.0), Vector2::new(0.0, 100.0));
/// let engagement = Engagement::new(pursuer, target, Vector2::zeros());
/// let mut law = PureProportionalNavigation::new(3.0, 100.0)?;
/// let command = law.update(&engagement, 0.01)?;
/// assert!((command.acceleration - Vector2::new(0.0, 18.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PureProportionalNavigation<T: RealField + Copy, const N: usize> {
    gains: NavigationGains<T>,
    dimension: PhantomData<SVector<T, N>>,
}

impl<T: RealField + Copy, const N: usize> PureProportionalNavigation<T, N> {
    /// Creates a pure PN law.
    ///
    /// # Arguments
    ///
    /// * `navigation_constant` - The navigation constant $N > 0$, typically 3 to 5.
    /// * `max_acceleration` - The acceleration limit $a_{\max} > 0$, in the units of the position
    ///   per second squared.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either argument is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if either is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::PureProportionalNavigation;
    ///
    /// let law = PureProportionalNavigation::<f64, 2>::new(0.0, 50.0);
    /// assert_eq!(law, Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(navigation_constant: T, max_acceleration: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            gains: NavigationGains::new(navigation_constant, max_acceleration)?,
            dimension: PhantomData,
        })
    }

    /// The navigation constant.
    ///
    /// # Returns
    ///
    /// The navigation constant $N$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::PureProportionalNavigation;
    ///
    /// assert_eq!(PureProportionalNavigation::<f64, 2>::new(3.0, 50.0)?.navigation_constant(), 3.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn navigation_constant(&self) -> T {
        self.gains.navigation_constant
    }

    /// The acceleration limit.
    ///
    /// # Returns
    ///
    /// The acceleration limit $a_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::PureProportionalNavigation;
    ///
    /// assert_eq!(PureProportionalNavigation::<f64, 2>::new(3.0, 50.0)?.max_acceleration(), 50.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_acceleration(&self) -> T {
        self.gains.max_acceleration
    }
}

impl<T: RealField + Copy, const N: usize> Guidance for PureProportionalNavigation<T, N> {
    type Scalar = T;
    type State = Engagement<T, N>;
    type Setpoint = AccelerationSetpoint<T, N>;

    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        let Some(kinematics) = engagement_kinematics(state, time_step)? else {
            return Ok(AccelerationSetpoint::new(SVector::zeros()));
        };
        let velocity = &state.pursuer.velocity;
        let command = match pure_pn_command(&kinematics, velocity, self.gains.navigation_constant) {
            Some(command) => command,
            None => saturate_direction(&pure_pn_direction(&kinematics, velocity), self.gains.max_acceleration)?,
        };
        saturate_acceleration(&command, self.gains.max_acceleration)
    }

    fn reset(&mut self) {}
}

/// True proportional navigation ([#17](https://github.com/jbrodovsky/orientate/issues/17)).
///
/// Commands an acceleration normal to the line of sight, proportional to the closing speed $V_c$
/// and the line-of-sight rate $\dot{\hat{u}}$, saturated in norm at $a_{\max}$:
///
/// ```math
/// a_c = \operatorname{sat}_{a_{\max}}\!\left( N V_c \dot{\hat{u}} \right), \qquad
/// V_c = -v_r \cdot \hat{u}, \qquad
/// \dot{\hat{u}} = \frac{v_r + V_c \hat{u}}{R}
/// ```
///
/// Returns zero when range $R$ is zero or the target is not closing ($V_c \le 0$). Stateless:
/// `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{Engagement, TrueProportionalNavigation};
/// use orientate::{Guidance, GuidanceError};
///
/// let pursuer = VehicleState::new(Vector3::zeros(), Vector3::new(300.0, 0.0, 0.0));
/// let target = VehicleState::new(Vector3::new(5000.0, 0.0, 0.0), Vector3::new(0.0, 100.0, 0.0));
/// let engagement = Engagement::new(pursuer, target, Vector3::zeros());
/// let mut law = TrueProportionalNavigation::new(4.0, 100.0)?;
/// let command = law.update(&engagement, 0.01)?;
/// assert!((command.acceleration - Vector3::new(0.0, 24.0, 0.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrueProportionalNavigation<T: RealField + Copy, const N: usize> {
    gains: NavigationGains<T>,
    dimension: PhantomData<SVector<T, N>>,
}

impl<T: RealField + Copy, const N: usize> TrueProportionalNavigation<T, N> {
    /// Creates a true PN law.
    ///
    /// # Arguments
    ///
    /// * `navigation_constant` - The navigation constant $N > 0$, typically 3 to 5.
    /// * `max_acceleration` - The acceleration limit $a_{\max} > 0$, in the units of the position
    ///   per second squared.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either argument is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if either is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::TrueProportionalNavigation;
    ///
    /// let law = TrueProportionalNavigation::<f64, 3>::new(4.0, f64::NAN);
    /// assert_eq!(law, Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(navigation_constant: T, max_acceleration: T) -> Result<Self, GuidanceError> {
        Ok(Self {
            gains: NavigationGains::new(navigation_constant, max_acceleration)?,
            dimension: PhantomData,
        })
    }

    /// The navigation constant.
    ///
    /// # Returns
    ///
    /// The navigation constant $N$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::TrueProportionalNavigation;
    ///
    /// assert_eq!(TrueProportionalNavigation::<f64, 3>::new(4.0, 100.0)?.navigation_constant(), 4.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn navigation_constant(&self) -> T {
        self.gains.navigation_constant
    }

    /// The acceleration limit.
    ///
    /// # Returns
    ///
    /// The acceleration limit $a_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::TrueProportionalNavigation;
    ///
    /// assert_eq!(TrueProportionalNavigation::<f64, 3>::new(4.0, 100.0)?.max_acceleration(), 100.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_acceleration(&self) -> T {
        self.gains.max_acceleration
    }
}

impl<T: RealField + Copy, const N: usize> Guidance for TrueProportionalNavigation<T, N> {
    type Scalar = T;
    type State = Engagement<T, N>;
    type Setpoint = AccelerationSetpoint<T, N>;

    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        let Some(kinematics) = engagement_kinematics(state, time_step)? else {
            return Ok(AccelerationSetpoint::new(SVector::zeros()));
        };
        let command = match true_pn_command(&kinematics, self.gains.navigation_constant) {
            Some(command) => command,
            None => saturate_direction(&kinematics.los_normal_velocity, self.gains.max_acceleration)?,
        };
        saturate_acceleration(&command, self.gains.max_acceleration)
    }

    fn reset(&mut self) {}
}

/// The proportional navigation law augmented by [`AugmentedProportionalNavigation`].
///
/// # Examples
///
/// ```
/// use orientate::vehicle::pronav::AugmentationBase;
///
/// assert_ne!(AugmentationBase::True, AugmentationBase::Pure);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AugmentationBase {
    /// Augments true PN, projecting target acceleration normal to the line of sight.
    True,
    /// Augments pure PN, projecting target acceleration normal to the pursuer's velocity.
    Pure,
}

/// Augmented proportional navigation for a maneuvering target.
///
/// Tracked in [#18](https://github.com/jbrodovsky/orientate/issues/18).
///
/// Adds half the navigation constant times the target's normal acceleration to either true PN
/// ([`AugmentationBase::True`], the default) or pure PN ([`AugmentationBase::Pure`]), saturated
/// in norm at $a_{\max}$:
///
/// ```math
/// \begin{aligned}
/// a_{c,\text{true}} &= \operatorname{sat}_{a_{\max}}\!\left(
///   N V_c \dot{\hat{u}} + \tfrac{N}{2} \left( a_T - (a_T \cdot \hat{u})\,\hat{u} \right)
/// \right), \\
/// a_{c,\text{pure}} &= \operatorname{sat}_{a_{\max}}\!\left(
///   a_{\text{PPN}} + \tfrac{N}{2} \left( a_T - (a_T \cdot \hat{v}_P)\,\hat{v}_P \right)
/// \right)
/// \end{aligned}
/// ```
///
/// Both reduce identically to [`TrueProportionalNavigation`] or [`PureProportionalNavigation`]
/// when `target_acceleration` is zero. Returns zero when range is zero, closing speed
/// $V_c \le 0$, or (for [`AugmentationBase::Pure`]) when the pursuer is stationary. Stateless:
/// `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{AugmentedProportionalNavigation, Engagement};
/// use orientate::{Guidance, GuidanceError};
///
/// let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(300.0, 0.0));
/// let target = VehicleState::new(Vector2::new(5000.0, 0.0), Vector2::zeros());
/// let engagement = Engagement::new(pursuer, target, Vector2::new(0.0, 20.0));
/// let mut law = AugmentedProportionalNavigation::<f64, 2>::new(4.0, 100.0)?;
/// let command = law.update(&engagement, 0.01)?;
/// assert!((command.acceleration - Vector2::new(0.0, 40.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AugmentedProportionalNavigation<T: RealField + Copy, const N: usize> {
    gains: NavigationGains<T>,
    base: AugmentationBase,
    dimension: PhantomData<SVector<T, N>>,
}

impl<T: RealField + Copy, const N: usize> AugmentedProportionalNavigation<T, N> {
    /// Creates an augmented PN law over [`AugmentationBase::True`].
    ///
    /// # Arguments
    ///
    /// * `navigation_constant` - The navigation constant $N > 0$, typically 3 to 5.
    /// * `max_acceleration` - The acceleration limit $a_{\max} > 0$, in the units of the position
    ///   per second squared.
    ///
    /// # Returns
    ///
    /// The law, augmenting true PN.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either argument is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if either is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::AugmentedProportionalNavigation;
    ///
    /// let law = AugmentedProportionalNavigation::<f64, 2>::new(4.0, -1.0);
    /// assert_eq!(law, Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(navigation_constant: T, max_acceleration: T) -> Result<Self, GuidanceError> {
        Self::with_base(navigation_constant, max_acceleration, AugmentationBase::True)
    }

    /// Creates an augmented PN law with an explicit base law.
    ///
    /// # Arguments
    ///
    /// * `navigation_constant` - The navigation constant $N > 0$, typically 3 to 5.
    /// * `max_acceleration` - The acceleration limit $a_{\max} > 0$, in the units of the position
    ///   per second squared.
    /// * `base` - Whether to augment true PN or pure PN.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either numeric argument is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if either is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::{AugmentationBase, AugmentedProportionalNavigation};
    ///
    /// let law = AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 100.0, AugmentationBase::Pure)?;
    /// assert_eq!(law.base(), AugmentationBase::Pure);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn with_base(
        navigation_constant: T,
        max_acceleration: T,
        base: AugmentationBase,
    ) -> Result<Self, GuidanceError> {
        Ok(Self {
            gains: NavigationGains::new(navigation_constant, max_acceleration)?,
            base,
            dimension: PhantomData,
        })
    }

    /// The base proportional navigation law being augmented.
    ///
    /// # Returns
    ///
    /// The [`AugmentationBase`] variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::{AugmentationBase, AugmentedProportionalNavigation};
    ///
    /// assert_eq!(
    ///     AugmentedProportionalNavigation::<f64, 2>::new(4.0, 100.0)?.base(),
    ///     AugmentationBase::True
    /// );
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn base(&self) -> AugmentationBase {
        self.base
    }

    /// The navigation constant.
    ///
    /// # Returns
    ///
    /// The navigation constant $N$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::AugmentedProportionalNavigation;
    ///
    /// assert_eq!(AugmentedProportionalNavigation::<f64, 2>::new(4.0, 100.0)?.navigation_constant(), 4.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn navigation_constant(&self) -> T {
        self.gains.navigation_constant
    }

    /// The acceleration limit.
    ///
    /// # Returns
    ///
    /// The acceleration limit $a_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::AugmentedProportionalNavigation;
    ///
    /// assert_eq!(AugmentedProportionalNavigation::<f64, 2>::new(4.0, 100.0)?.max_acceleration(), 100.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_acceleration(&self) -> T {
        self.gains.max_acceleration
    }
}

impl<T: RealField + Copy, const N: usize> Guidance for AugmentedProportionalNavigation<T, N> {
    type Scalar = T;
    type State = Engagement<T, N>;
    type Setpoint = AccelerationSetpoint<T, N>;

    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        let Some(kinematics) = engagement_kinematics(state, time_step)? else {
            return Ok(AccelerationSetpoint::new(SVector::zeros()));
        };
        let half = T::one() / (T::one() + T::one());
        let augmentation_gain = self.gains.navigation_constant * half;
        let max_acceleration = self.gains.max_acceleration;
        let command = match self.base {
            AugmentationBase::True => {
                let (target_projected, target_peak) =
                    project_orthogonal(&state.target_acceleration, &kinematics.unit_los);
                match true_pn_command(&kinematics, self.gains.navigation_constant) {
                    Some(command) => augment_scaled(
                        command,
                        &target_projected,
                        target_peak,
                        augmentation_gain,
                        max_acceleration,
                    )?,
                    None => saturate_direction(&kinematics.los_normal_velocity, max_acceleration)?,
                }
            }
            AugmentationBase::Pure => {
                let Some(unit_velocity) = unit_direction(&state.pursuer.velocity)? else {
                    return Ok(AccelerationSetpoint::new(SVector::zeros()));
                };
                let velocity = &state.pursuer.velocity;
                let (target_projected, target_peak) = project_orthogonal(&state.target_acceleration, &unit_velocity);
                match pure_pn_command(&kinematics, velocity, self.gains.navigation_constant) {
                    Some(command) => augment_scaled(
                        command,
                        &target_projected,
                        target_peak,
                        augmentation_gain,
                        max_acceleration,
                    )?,
                    None => saturate_direction(&pure_pn_direction(&kinematics, velocity), max_acceleration)?,
                }
            }
        };
        saturate_acceleration(&command, self.gains.max_acceleration)
    }

    fn reset(&mut self) {}
}

/// Optimal guidance with a terminal-angle constraint.
///
/// Tracked in [#27](https://github.com/jbrodovsky/orientate/issues/27).
///
/// Uses closed-form energy-optimal impact-angle control guidance (Ryoo, Cho and Tahk, 2005) to
/// intercept the target while aligning the terminal velocity along `impact_direction`, saturated
/// in norm at $a_{\max}$:
///
/// ```math
/// a_c = \operatorname{sat}_{a_{\max}}\!\left(
///   4 V_c \dot{\hat{u}}
///   + \frac{2 \left( v_{T,\perp} - U \hat{u}_{f,\perp} \right)}{t_{\text{go}}}
///   + 3 a_{T,\perp}
/// \right), \qquad t_{\text{go}} = \frac{R}{V_c}
/// ```
///
/// where $U = \lVert v_P \rVert$ and the $\perp$ subscript denotes projection orthogonal to the
/// unit line of sight $\hat{u}$. When the desired approach is more than $90^\circ$ off the line
/// of sight ($\hat{u}_f \cdot \hat{u} < 0$), $\hat{u}_{f,\perp}$ is normalized (using a
/// deterministic orthogonal vector when strictly antiparallel) so the turn command stays strong
/// through large angle offsets. Returns zero when range is zero or closing speed $V_c \le 0$.
/// Stateless: `time_step` is checked, not used.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{Engagement, TerminalAngleGuidance};
/// use orientate::{Guidance, GuidanceError};
///
/// // Approaching straight along +x at 100 m/s toward a target 1000 m ahead, requesting a -y
/// // impact direction: t_go = 10 s, so curve upward at 20 m/s^2 first to drop down at impact.
/// let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(100.0, 0.0));
/// let target = VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::zeros());
/// let engagement = Engagement::new(pursuer, target, Vector2::zeros());
/// let mut law = TerminalAngleGuidance::new(Vector2::new(0.0, -1.0), 100.0)?;
/// let command = law.update(&engagement, 0.01)?;
/// assert!((command.acceleration - Vector2::new(0.0, 20.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalAngleGuidance<T: RealField + Copy, const N: usize> {
    impact_direction: SVector<T, N>,
    unit_impact: SVector<T, N>,
    max_acceleration: T,
}

impl<T: RealField + Copy, const N: usize> TerminalAngleGuidance<T, N> {
    /// Creates a terminal-angle law.
    ///
    /// # Arguments
    ///
    /// * `impact_direction` - The direction the pursuer should travel at intercept, nonzero. Its
    ///   length is not used.
    /// * `max_acceleration` - The acceleration limit $a_{\max} > 0$, in the units of the position
    ///   per second squared.
    ///
    /// # Returns
    ///
    /// The law.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any argument or the length of `impact_direction` is a NaN
    /// or $\pm\infty$, and [`GuidanceError::InvalidParameter`] if `impact_direction` is zero or
    /// `max_acceleration` is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::TerminalAngleGuidance;
    ///
    /// let law = TerminalAngleGuidance::new(Vector2::<f64>::zeros(), 100.0);
    /// assert_eq!(law, Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(impact_direction: SVector<T, N>, max_acceleration: T) -> Result<Self, GuidanceError> {
        finite_vector(&impact_direction)?;
        let Some((unit_impact, _)) = normalize_with_norm(&impact_direction)? else {
            return Err(GuidanceError::InvalidParameter);
        };
        Ok(Self {
            impact_direction,
            unit_impact,
            max_acceleration: positive(max_acceleration)?,
        })
    }

    /// The commanded direction of travel at intercept.
    ///
    /// # Returns
    ///
    /// The impact direction, as given to [`TerminalAngleGuidance::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::TerminalAngleGuidance;
    ///
    /// let law = TerminalAngleGuidance::new(Vector2::new(0.0, -1.0), 100.0)?;
    /// assert_eq!(law.impact_direction(), Vector2::new(0.0, -1.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn impact_direction(&self) -> SVector<T, N> {
        self.impact_direction
    }

    /// The acceleration limit.
    ///
    /// # Returns
    ///
    /// The acceleration limit $a_{\max}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::pronav::TerminalAngleGuidance;
    ///
    /// assert_eq!(TerminalAngleGuidance::new(Vector2::new(1.0, 0.0), 100.0)?.max_acceleration(), 100.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_acceleration(&self) -> T {
        self.max_acceleration
    }
}

impl<T: RealField + Copy, const N: usize> Guidance for TerminalAngleGuidance<T, N> {
    type Scalar = T;
    type State = Engagement<T, N>;
    type Setpoint = AccelerationSetpoint<T, N>;

    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        let Some(kinematics) = engagement_kinematics(state, time_step)? else {
            return Ok(AccelerationSetpoint::new(SVector::zeros()));
        };
        let two = T::one() + T::one();
        let three = two + T::one();
        let four = two + two;

        let unit_los = kinematics.unit_los;
        let pursuer_peak = state.pursuer.velocity.amax();
        let pursuer_scaled_norm = if pursuer_peak == T::zero() {
            T::zero()
        } else {
            state.pursuer.velocity.unscale(pursuer_peak).norm()
        };
        let (target_velocity_projected, target_velocity_peak) = project_orthogonal(&state.target.velocity, &unit_los);
        let (target_accel_projected, target_accel_peak) = project_orthogonal(&state.target_acceleration, &unit_los);

        let impact_dot = self.unit_impact.dot(&unit_los);
        let raw_impact_normal = self.unit_impact - unit_los * impact_dot;
        let impact_normal = if impact_dot < T::zero() {
            match normalize_with_norm(&raw_impact_normal)? {
                Some((unit, _)) if raw_impact_normal.norm() > T::default_epsilon().sqrt() => unit,
                _ => orthogonal_unit(&unit_los),
            }
        } else {
            raw_impact_normal
        };

        let common_scale = target_velocity_peak.max(pursuer_peak);
        let bias_scaled = if common_scale == T::zero() {
            SVector::zeros()
        } else {
            target_velocity_projected.scale(target_velocity_peak / common_scale)
                - impact_normal.scale((pursuer_peak / common_scale) * pursuer_scaled_norm)
        };
        let augment_accel = |base| {
            augment_scaled(
                base,
                &target_accel_projected,
                target_accel_peak,
                three,
                self.max_acceleration,
            )
        };
        let time_to_go = kinematics.range / kinematics.closing_speed;
        let pn_term = true_pn_command(&kinematics, four);
        let command = if time_to_go.is_finite() {
            // The direction the command tends to as the closing speed over range grows.
            let fallback = || {
                // Both terms are shrunk by `scale` so that their sum cannot overflow.
                let scale = kinematics.los_normal_velocity.amax().max(common_scale);
                let direction = if scale == T::zero() {
                    SVector::zeros()
                } else {
                    kinematics.los_normal_velocity.unscale(scale).scale(two) + bias_scaled.scale(common_scale / scale)
                };
                if direction.amax() == T::zero() {
                    augment_accel(SVector::zeros())
                } else {
                    saturate_direction(&direction, self.max_acceleration)
                }
            };
            match pn_term {
                Some(pn_term) if time_to_go > T::zero() => {
                    let bias_term = if bias_scaled.amax() == T::zero() {
                        Some(SVector::zeros())
                    } else {
                        let ratio = common_scale / time_to_go;
                        let bias_factor = if ratio.is_finite() {
                            two * ratio
                        } else {
                            (common_scale * two) / time_to_go
                        };
                        bias_factor
                            .is_finite()
                            .then(|| finite_or_none(bias_scaled.scale(bias_factor)))
                            .flatten()
                    };
                    match bias_term.and_then(|term| finite_or_none(pn_term + term)) {
                        Some(sum) => augment_accel(sum)?,
                        None => fallback()?,
                    }
                }
                _ => fallback()?,
            }
        } else {
            match pn_term {
                Some(pn_term) => augment_accel(pn_term)?,
                None => saturate_direction(&kinematics.los_normal_velocity, self.max_acceleration)?,
            }
        };
        saturate_acceleration(&command, self.max_acceleration)
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector2;

    fn engagement() -> Engagement<f64, 2> {
        let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(300.0, 0.0));
        let target = VehicleState::new(Vector2::new(5000.0, 1000.0), Vector2::new(-200.0, 0.0));
        Engagement::new(pursuer, target, Vector2::zeros())
    }

    #[test]
    fn terminal_angle_matches_analytic_bias_and_handles_antiparallel_case() {
        let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(100.0, 0.0));
        let target = VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::zeros());
        let engagement = Engagement::new(pursuer, target, Vector2::zeros());

        let mut dive = TerminalAngleGuidance::<f64, 2>::new(Vector2::new(0.0, -1.0), 100.0).unwrap();
        let command = dive.update(&engagement, 0.01).unwrap().acceleration;
        assert!((command - Vector2::new(0.0, 20.0)).norm() < 1e-12);
        assert!(command.dot(&Vector2::x()).abs() < 1e-12);

        // Straight along the requested impact direction gives zero command.
        let mut head_on = TerminalAngleGuidance::<f64, 2>::new(Vector2::new(1.0, 0.0), 100.0).unwrap();
        assert!(head_on.update(&engagement, 0.01).unwrap().acceleration.norm() < 1e-12);

        // Antiparallel impact direction still commands a strong lateral turn normal to LOS.
        let mut reverse = TerminalAngleGuidance::<f64, 2>::new(Vector2::new(-1.0, 0.0), 100.0).unwrap();
        let reverse_cmd = reverse.update(&engagement, 0.01).unwrap().acceleration;
        assert!((reverse_cmd.norm() - 20.0_f64).abs() < 1e-12);
        assert!(reverse_cmd.dot(&Vector2::x()).abs() < 1e-12);

        // Edge cases and validation.
        assert_eq!(
            dive.update(&Engagement::new(pursuer, pursuer, Vector2::zeros()), 0.01)
                .unwrap()
                .acceleration,
            Vector2::zeros()
        );
        let mut bad = engagement;
        bad.target_acceleration.x = f64::NAN;
        assert_eq!(dive.update(&bad, 0.01), Err(GuidanceError::NonFinite));
        assert_eq!(dive.update(&engagement, 0.0), Err(GuidanceError::InvalidParameter));
        dive.reset();
    }

    #[test]
    fn augmented_pn_supports_true_and_pure_bases_and_matches_pn_when_target_does_not_maneuver() {
        let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(300.0, 0.0));
        let target = VehicleState::new(Vector2::new(5000.0, 500.0), Vector2::new(-100.0, 50.0));
        let unaccelerated = Engagement::new(pursuer, target, Vector2::zeros());
        let maneuvering = Engagement::new(pursuer, target, Vector2::new(10.0, 20.0));

        let mut true_pn = TrueProportionalNavigation::<f64, 2>::new(4.0, 200.0).unwrap();
        let mut pure_pn = PureProportionalNavigation::<f64, 2>::new(4.0, 200.0).unwrap();
        let mut apn_true = AugmentedProportionalNavigation::<f64, 2>::new(4.0, 200.0).unwrap();
        let mut apn_pure =
            AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 200.0, AugmentationBase::Pure).unwrap();

        assert_eq!(
            apn_true.update(&unaccelerated, 0.01),
            true_pn.update(&unaccelerated, 0.01)
        );
        assert_eq!(
            apn_pure.update(&unaccelerated, 0.01),
            pure_pn.update(&unaccelerated, 0.01)
        );

        let unit_los = (target.position - pursuer.position).normalize();
        let apn_true_cmd = apn_true.update(&maneuvering, 0.01).unwrap().acceleration;
        let apn_pure_cmd = apn_pure.update(&maneuvering, 0.01).unwrap().acceleration;
        assert!(apn_true_cmd.dot(&unit_los).abs() < 1e-12);
        assert!(apn_pure_cmd.dot(&pursuer.velocity.normalize()).abs() < 1e-12);

        let stationary_pursuer = Engagement::new(
            VehicleState::new(Vector2::zeros(), Vector2::zeros()),
            target,
            Vector2::new(0.0, 20.0),
        );
        assert_eq!(
            apn_pure.update(&stationary_pursuer, 0.01).unwrap().acceleration,
            Vector2::zeros()
        );
        apn_true.reset();
        apn_pure.reset();
    }

    #[test]
    fn pure_and_true_pn_match_analytic_vectors_and_edge_cases() {
        let pursuer = VehicleState::new(Vector2::zeros(), Vector2::new(300.0, 0.0));
        let target = VehicleState::new(Vector2::new(5000.0, 0.0), Vector2::new(0.0, 100.0));
        let engagement = Engagement::new(pursuer, target, Vector2::zeros());

        let mut pure = PureProportionalNavigation::<f64, 2>::new(3.0, 50.0).unwrap();
        let mut truth = TrueProportionalNavigation::<f64, 2>::new(4.0, 50.0).unwrap();
        let pure_cmd = pure.update(&engagement, 0.01).unwrap().acceleration;
        let true_cmd = truth.update(&engagement, 0.01).unwrap().acceleration;
        assert!((pure_cmd - Vector2::new(0.0, 18.0)).norm() < 1e-12);
        assert!((true_cmd - Vector2::new(0.0, 24.0)).norm() < 1e-12);
        assert!(pure_cmd.dot(&pursuer.velocity).abs() < 1e-12);
        assert!(true_cmd.dot(&(target.position - pursuer.position)).abs() < 1e-12);

        // Saturation clamps huge LOS rate.
        let close = Engagement::new(
            pursuer,
            VehicleState::new(Vector2::new(1.0, 0.0), Vector2::new(0.0, 100.0)),
            Vector2::zeros(),
        );
        assert!((pure.update(&close, 0.01).unwrap().acceleration.norm() - 50.0).abs() < 1e-12);
        assert!((truth.update(&close, 0.01).unwrap().acceleration.norm() - 50.0).abs() < 1e-12);

        // Zero range, diverging target, and stationary pursuer (PPN) return zero.
        let coincident = Engagement::new(pursuer, pursuer, Vector2::zeros());
        assert_eq!(pure.update(&coincident, 0.01).unwrap().acceleration, Vector2::zeros());
        assert_eq!(truth.update(&coincident, 0.01).unwrap().acceleration, Vector2::zeros());
        let diverging = Engagement::new(
            pursuer,
            VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::new(400.0, 10.0)),
            Vector2::zeros(),
        );
        assert_eq!(pure.update(&diverging, 0.01).unwrap().acceleration, Vector2::zeros());
        assert_eq!(truth.update(&diverging, 0.01).unwrap().acceleration, Vector2::zeros());
        let stationary_pursuer = Engagement::new(
            VehicleState::new(Vector2::zeros(), Vector2::zeros()),
            VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::new(-100.0, 20.0)),
            Vector2::zeros(),
        );
        assert_eq!(
            pure.update(&stationary_pursuer, 0.01).unwrap().acceleration,
            Vector2::zeros()
        );

        // Invalid time step and non-finite inputs are rejected.
        assert_eq!(pure.update(&engagement, 0.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(truth.update(&engagement, f64::NAN), Err(GuidanceError::NonFinite));
        let mut bad = engagement;
        bad.target.position.y = f64::INFINITY;
        assert_eq!(pure.update(&bad, 0.01), Err(GuidanceError::NonFinite));
        assert_eq!(truth.update(&bad, 0.01), Err(GuidanceError::NonFinite));
        pure.reset();
        truth.reset();
    }

    #[test]
    fn gains_are_validated_and_kept() {
        assert_eq!(NavigationGains::new(0.0, 1.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(NavigationGains::new(1.0, f64::INFINITY), Err(GuidanceError::NonFinite));
        let pure = PureProportionalNavigation::<f64, 2>::new(3.0, 50.0).unwrap();
        let truth = TrueProportionalNavigation::<f64, 2>::new(4.0, 60.0).unwrap();
        let augmented = AugmentedProportionalNavigation::<f64, 2>::new(5.0, 70.0).unwrap();
        assert_eq!((pure.navigation_constant(), pure.max_acceleration()), (3.0, 50.0));
        assert_eq!((truth.navigation_constant(), truth.max_acceleration()), (4.0, 60.0));
        assert_eq!(
            (augmented.navigation_constant(), augmented.max_acceleration()),
            (5.0, 70.0)
        );
    }

    #[test]
    fn terminal_angle_parameters_are_validated() {
        let zero = TerminalAngleGuidance::new(Vector2::<f64>::zeros(), 1.0);
        let nan = TerminalAngleGuidance::new(Vector2::new(f64::NAN, 1.0), 1.0);
        let overflow = TerminalAngleGuidance::new(Vector2::new(f64::MAX, f64::MAX), 1.0);
        assert_eq!(zero, Err(GuidanceError::InvalidParameter));
        assert_eq!(nan, Err(GuidanceError::NonFinite));
        assert_eq!(overflow, Err(GuidanceError::NonFinite));
        assert_eq!(
            TerminalAngleGuidance::new(Vector2::new(1.0, 0.0), 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        let law = TerminalAngleGuidance::new(Vector2::new(0.0, -2.0), 9.0).unwrap();
        assert_eq!(
            (law.impact_direction(), law.max_acceleration()),
            (Vector2::new(0.0, -2.0), 9.0)
        );
    }

    #[test]
    fn setpoint_and_engagement_report_finiteness() {
        assert!(engagement().is_finite());
        assert!(AccelerationSetpoint::new(Vector2::new(1.0, 2.0)).is_finite());
        assert!(!AccelerationSetpoint::new(Vector2::new(f64::NAN, 2.0)).is_finite());
    }
}
