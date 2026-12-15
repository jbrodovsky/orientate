//! Proportional navigation and terminal-angle guidance for intercept and homing (v0.4, placeholders).
//!
//! Commands an acceleration proportional to the closing speed $V_c$ and the line-of-sight rate
//! $\dot{\lambda}$, with navigation constant $N$ (typically 3 to 5):
//!
//! ```math
//! a_c = N V_c \dot{\lambda}
//! ```
//!
//! Every law here is a placeholder: the types, constructors and parameter checks are in place,
//! but [`Guidance::update`] returns [`GuidanceError::NotImplemented`] after checking its inputs.
//! The signatures are provisional and may change when the laws are written.
//!
//! - [`PureProportionalNavigation`]: acceleration normal to the pursuer's velocity
//!   ([#17](https://github.com/jbrodovsky/orientate/issues/17))
//! - [`TrueProportionalNavigation`]: acceleration normal to the line of sight
//!   ([#17](https://github.com/jbrodovsky/orientate/issues/17))
//! - [`AugmentedProportionalNavigation`]: adds the target's acceleration for a maneuvering
//!   target ([#18](https://github.com/jbrodovsky/orientate/issues/18))
//! - [`TerminalAngleGuidance`]: optimal guidance that also meets a terminal approach direction
//!   ([#27](https://github.com/jbrodovsky/orientate/issues/27))
//!
//! # Examples
//!
//! The placeholders build and check their inputs, then report that they are not written yet:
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
//! let mut law = TrueProportionalNavigation::new(4.0, 100.0)?;
//! assert_eq!(law.update(&engagement, 0.01), Err(GuidanceError::NotImplemented));
//! # Ok::<(), GuidanceError>(())
//! ```

// TODO(James): this module is placeholder scaffolding only. Write the laws, settle the state and
// setpoint types, and drop `GuidanceError::NotImplemented` once nothing returns it.

use core::marker::PhantomData;

use nalgebra::{ComplexField, RealField, SVector};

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

/// Checks the inputs every placeholder update reads, then reports that the law is not written.
fn placeholder_update<T: RealField + Copy, const N: usize>(
    state: &Engagement<T, N>,
    time_step: T,
) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
    positive(time_step)?;
    if !state.is_finite() {
        return Err(GuidanceError::NonFinite);
    }
    Err(GuidanceError::NotImplemented)
}

/// Pure proportional navigation (placeholder, [#17](https://github.com/jbrodovsky/orientate/issues/17)).
///
/// Commands an acceleration normal to the pursuer's velocity, proportional to the line-of-sight
/// rate, saturated at `max_acceleration`.
///
/// TODO(James): write the law and its equation. Until then [`Guidance::update`] returns
/// [`GuidanceError::NotImplemented`].
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{Engagement, PureProportionalNavigation};
/// use orientate::{Guidance, GuidanceError};
///
/// let still = VehicleState::new(Vector2::zeros(), Vector2::new(1.0, 0.0));
/// let engagement = Engagement::new(still, still, Vector2::zeros());
/// let mut law = PureProportionalNavigation::new(3.0, 50.0)?;
/// assert_eq!(law.update(&engagement, 0.01), Err(GuidanceError::NotImplemented));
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

    // TODO(James): pure PN (#17).
    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        placeholder_update(state, time_step)
    }

    fn reset(&mut self) {}
}

/// True proportional navigation (placeholder, [#17](https://github.com/jbrodovsky/orientate/issues/17)).
///
/// Commands an acceleration normal to the line of sight, proportional to the closing speed and
/// the line-of-sight rate, saturated at `max_acceleration`.
///
/// TODO(James): write the law and its equation. Until then [`Guidance::update`] returns
/// [`GuidanceError::NotImplemented`].
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{Engagement, TrueProportionalNavigation};
/// use orientate::{Guidance, GuidanceError};
///
/// let still = VehicleState::new(Vector3::zeros(), Vector3::new(1.0, 0.0, 0.0));
/// let engagement = Engagement::new(still, still, Vector3::zeros());
/// let mut law = TrueProportionalNavigation::new(4.0, 100.0)?;
/// assert_eq!(law.update(&engagement, 0.01), Err(GuidanceError::NotImplemented));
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

    // TODO(James): true PN (#17).
    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        placeholder_update(state, time_step)
    }

    fn reset(&mut self) {}
}

/// Augmented proportional navigation for a maneuvering target (placeholder).
///
/// Tracked in [#18](https://github.com/jbrodovsky/orientate/issues/18).
///
/// Adds a term for the target's acceleration, read from
/// [`Engagement::target_acceleration`], to a PN command, saturated at `max_acceleration`.
///
/// TODO(James): write the law and its equation, and decide whether it augments pure or true PN.
/// Until then [`Guidance::update`] returns [`GuidanceError::NotImplemented`].
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{AugmentedProportionalNavigation, Engagement};
/// use orientate::{Guidance, GuidanceError};
///
/// let still = VehicleState::new(Vector2::zeros(), Vector2::new(1.0, 0.0));
/// let engagement = Engagement::new(still, still, Vector2::new(0.0, 30.0));
/// let mut law = AugmentedProportionalNavigation::new(4.0, 100.0)?;
/// assert_eq!(law.update(&engagement, 0.01), Err(GuidanceError::NotImplemented));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AugmentedProportionalNavigation<T: RealField + Copy, const N: usize> {
    gains: NavigationGains<T>,
    dimension: PhantomData<SVector<T, N>>,
}

impl<T: RealField + Copy, const N: usize> AugmentedProportionalNavigation<T, N> {
    /// Creates an augmented PN law.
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
    /// use orientate::vehicle::pronav::AugmentedProportionalNavigation;
    ///
    /// let law = AugmentedProportionalNavigation::<f64, 2>::new(4.0, -1.0);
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

    // TODO(James): augmented PN (#18).
    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        placeholder_update(state, time_step)
    }

    fn reset(&mut self) {}
}

/// Optimal guidance with a terminal-angle constraint (placeholder).
///
/// Tracked in [#27](https://github.com/jbrodovsky/orientate/issues/27).
///
/// Steers onto the target and arrives travelling along `impact_direction`, with the command
/// saturated at `max_acceleration`.
///
/// TODO(James): choose the formulation (cost, gains, time-to-go estimate) and write the law.
/// Until then [`Guidance::update`] returns [`GuidanceError::NotImplemented`].
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::pronav::{Engagement, TerminalAngleGuidance};
/// use orientate::{Guidance, GuidanceError};
///
/// let still = VehicleState::new(Vector2::zeros(), Vector2::new(1.0, 0.0));
/// let engagement = Engagement::new(still, still, Vector2::zeros());
/// let mut law = TerminalAngleGuidance::new(Vector2::new(0.0, -1.0), 100.0)?;
/// assert_eq!(law.update(&engagement, 0.01), Err(GuidanceError::NotImplemented));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalAngleGuidance<T: RealField + Copy, const N: usize> {
    impact_direction: SVector<T, N>,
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
        positive(impact_direction.norm())?;
        Ok(Self {
            impact_direction,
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

    // TODO(James): terminal-angle guidance (#27).
    fn update(&mut self, state: &Engagement<T, N>, time_step: T) -> Result<AccelerationSetpoint<T, N>, GuidanceError> {
        placeholder_update(state, time_step)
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

    fn assert_placeholder<G>(law: &mut G)
    where
        G: Guidance<Scalar = f64, State = Engagement<f64, 2>, Setpoint = AccelerationSetpoint<f64, 2>>,
    {
        let mut bad = engagement();
        bad.target_acceleration.x = f64::NAN;
        assert_eq!(law.update(&engagement(), 0.01), Err(GuidanceError::NotImplemented));
        assert_eq!(law.update(&engagement(), 0.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(law.update(&engagement(), f64::NAN), Err(GuidanceError::NonFinite));
        assert_eq!(law.update(&bad, 0.01), Err(GuidanceError::NonFinite));
        law.reset();
    }

    #[test]
    fn placeholders_check_inputs_then_report_not_implemented() {
        assert_placeholder(&mut PureProportionalNavigation::new(3.0, 50.0).unwrap());
        assert_placeholder(&mut TrueProportionalNavigation::new(4.0, 50.0).unwrap());
        assert_placeholder(&mut AugmentedProportionalNavigation::new(4.0, 50.0).unwrap());
        assert_placeholder(&mut TerminalAngleGuidance::new(Vector2::new(0.0, -1.0), 50.0).unwrap());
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
