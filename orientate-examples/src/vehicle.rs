//! Vehicle plants and disturbances: a kinematic unicycle carried by wind or current.
//!
//! [`Unicycle`] moves at a constant speed $U$ through the air or water along its heading $\psi$
//! and turns at a commanded, limited rate. A [`Drift`] is the velocity $w$ of that air or water
//! over the ground, so the vehicle's ground velocity is
//!
//! ```math
//! v = U \begin{bmatrix} \cos\psi \\ \sin\psi \end{bmatrix} + w
//! ```
//!
//! and its course over the ground differs from its heading whenever $w$ has a component across
//! it. [`HeadingAutopilot`] turns a [`CourseSetpoint`] into a turn rate by steering the heading
//! onto the commanded course, as a vehicle with a compass but no ground-track feedback does: in
//! a crosswind or current it crabs, and that is what
//! [`IntegralLineOfSight`](orientate::vehicle::path::IntegralLineOfSight) corrects. The drift is
//! uniform in space, since wind and current change little over the area a guidance test covers.
//! [`ConstantDrift`] is steady and [`GustingDrift`] adds repeating gusts.
//!
//! # Examples
//!
//! LOS guidance bringing a unicycle onto a line from 30 m to its side:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::vehicle::path::{Line, LineOfSight, PathState};
//! use orientate::{Guidance, GuidanceError};
//! use orientate_examples::vehicle::{ConstantDrift, Drift, HeadingAutopilot, Unicycle};
//!
//! let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
//! let mut law = LineOfSight::new(20.0)?;
//! let autopilot = HeadingAutopilot::new(2.0)?;
//! let calm = ConstantDrift::new(Vector2::zeros())?;
//! let mut vehicle = Unicycle::new(Vector2::new(0.0, 30.0), 0.0, 5.0, 1.0)?;
//! let time_step = 0.05;
//! for step in 0..1200_u32 {
//!     let drift = calm.velocity(f64::from(step) * time_step)?;
//!     let state = PathState::new(&vehicle.vehicle_state(&drift), &line)?;
//!     let setpoint = law.update(&state, time_step)?;
//!     let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading())?;
//!     vehicle.step(turn_rate, &drift, time_step)?;
//! }
//! assert!(vehicle.position().y.abs() < 1e-3);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, Vector2};
use orientate::GuidanceError;
use orientate::vehicle::VehicleState;
use orientate::vehicle::path::CourseSetpoint;

/// A kinematic unicycle: constant speed along its heading, a limited turn rate, and drift.
///
/// ```math
/// \dot{p} = U \begin{bmatrix} \cos\psi \\ \sin\psi \end{bmatrix} + w, \qquad
/// \dot{\psi} = \operatorname{sat}_{r_{\max}}(r)
/// ```
///
/// with position $p$, heading $\psi$ measured from the first axis toward the second (the
/// convention of [`orientate::vehicle`]), speed $U > 0$ through the air or water, turn rate $r$
/// limited to $|r| \le r_{\max}$, and drift velocity $w$. [`Unicycle::step`] integrates it
/// exactly for a turn rate and drift held over the step.
///
/// # Examples
///
/// ```
/// use core::f64::consts::{FRAC_PI_2, PI};
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::vehicle::Unicycle;
///
/// // A half turn at the turn-rate limit traces a semicircle of radius U / r_max = 10.
/// let mut vehicle = Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5)?;
/// vehicle.step(1.0, &Vector2::zeros(), PI / 0.5)?;
/// assert!((vehicle.position() - Vector2::new(0.0, 20.0)).norm() < 1e-12);
/// assert!((vehicle.heading() - PI).abs() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unicycle<T: RealField + Copy> {
    position: Vector2<T>,
    heading: T,
    speed: T,
    max_turn_rate: T,
}

impl<T: RealField + Copy> Unicycle<T> {
    /// Creates a unicycle.
    ///
    /// # Arguments
    ///
    /// * `position` - The initial position $p_0$.
    /// * `heading` - The initial heading $\psi_0$, in radians; wrapped into $(-\pi, \pi]$.
    /// * `speed` - The speed $U > 0$ through the air or water.
    /// * `max_turn_rate` - The turn-rate limit $r_{\max} > 0$, in rad/s.
    ///
    /// # Returns
    ///
    /// The unicycle.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if the speed or the turn-rate limit is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// assert!(Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5).is_ok());
    /// assert_eq!(Unicycle::new(Vector2::zeros(), 0.0, 0.0, 0.5), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(Unicycle::new(Vector2::zeros(), f64::NAN, 5.0, 0.5), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(position: Vector2<T>, heading: T, speed: T, max_turn_rate: T) -> Result<Self, GuidanceError> {
        finite_vector(&position)?;
        Ok(Self {
            position,
            heading: wrap_angle(finite(heading)?),
            speed: positive(speed)?,
            max_turn_rate: positive(max_turn_rate)?,
        })
    }

    /// Advances the unicycle by one step.
    ///
    /// The turn rate $r$ is clamped to $\pm r_{\max}$, and it and the drift $w$ are held over
    /// the step, so the vehicle flies an arc through the medium while the medium moves:
    ///
    /// ```math
    /// \psi_{k+1} = \psi_k + r \Delta t, \qquad
    /// p_{k+1} = p_k + U \Delta t \operatorname{sinc}\!\left( \tfrac{r \Delta t}{2} \right)
    ///   \begin{bmatrix} \cos(\psi_k + r \Delta t / 2) \\ \sin(\psi_k + r \Delta t / 2) \end{bmatrix}
    ///   + w \Delta t
    /// ```
    ///
    /// which is exact, with the heading then wrapped into $(-\pi, \pi]$.
    ///
    /// # Arguments
    ///
    /// * `turn_rate` - The commanded turn rate $r$, in rad/s, before the limit.
    /// * `drift_velocity` - The drift $w$ over the step.
    /// * `time_step` - The step $\Delta t > 0$, in seconds.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the state has advanced.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, or if the new
    /// position overflows, and [`GuidanceError::InvalidParameter`] if `time_step` is not $> 0$.
    /// On `Err` the state is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// // Heading along the first axis at 5 m/s in a 1 m/s current along the second.
    /// let mut vehicle = Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5)?;
    /// vehicle.step(0.0, &Vector2::new(0.0, 1.0), 2.0)?;
    /// assert_eq!(vehicle.position(), &Vector2::new(10.0, 2.0));
    /// assert_eq!(vehicle.step(0.0, &Vector2::zeros(), 0.0), Err(GuidanceError::InvalidParameter));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step(&mut self, turn_rate: T, drift_velocity: &Vector2<T>, time_step: T) -> Result<(), GuidanceError> {
        let turn_rate = finite(turn_rate)?;
        finite_vector(drift_velocity)?;
        let time_step = positive(time_step)?;
        let turn_rate = turn_rate.clamp(-self.max_turn_rate, self.max_turn_rate);
        let half = T::one() / (T::one() + T::one());
        let half_turn = turn_rate * time_step * half;
        let mean_heading = self.heading + half_turn;
        let through_medium =
            Vector2::new(mean_heading.cos(), mean_heading.sin()) * (self.speed * time_step * sinc(half_turn));
        let position = self.position + through_medium + drift_velocity * time_step;
        finite_vector(&position)?;
        self.position = position;
        self.heading = wrap_angle(self.heading + turn_rate * time_step);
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
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// assert_eq!(Unicycle::new(Vector2::new(1.0, 2.0), 0.0, 5.0, 0.5)?.position(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn position(&self) -> &Vector2<T> {
        &self.position
    }

    /// The current heading.
    ///
    /// # Returns
    ///
    /// The heading $\psi_k \in (-\pi, \pi]$, the direction the vehicle points.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// assert!((Unicycle::new(Vector2::zeros(), -PI, 5.0, 0.5)?.heading() - PI).abs() < 1e-15);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn heading(&self) -> T {
        self.heading
    }

    /// The speed through the air or water.
    ///
    /// # Returns
    ///
    /// The speed $U$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// assert_eq!(Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5)?.speed(), 5.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn speed(&self) -> T {
        self.speed
    }

    /// The turn-rate limit.
    ///
    /// # Returns
    ///
    /// The limit $r_{\max}$, in rad/s.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// assert_eq!(Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5)?.max_turn_rate(), 0.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn max_turn_rate(&self) -> T {
        self.max_turn_rate
    }

    /// The velocity over the ground in a given drift.
    ///
    /// ```math
    /// v = U \begin{bmatrix} \cos\psi \\ \sin\psi \end{bmatrix} + w
    /// ```
    ///
    /// # Arguments
    ///
    /// * `drift_velocity` - The drift $w$.
    ///
    /// # Returns
    ///
    /// The ground velocity $v$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// let vehicle = Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5)?;
    /// assert_eq!(vehicle.ground_velocity(&Vector2::new(-1.0, 1.0)), Vector2::new(4.0, 1.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn ground_velocity(&self, drift_velocity: &Vector2<T>) -> Vector2<T> {
        Vector2::new(self.heading.cos(), self.heading.sin()) * self.speed + drift_velocity
    }

    /// The position and ground velocity a guidance law reads.
    ///
    /// # Arguments
    ///
    /// * `drift_velocity` - The drift $w$.
    ///
    /// # Returns
    ///
    /// The vehicle state $(p, v)$, with $v$ from [`Unicycle::ground_velocity`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::Unicycle;
    ///
    /// let vehicle = Unicycle::new(Vector2::new(3.0, 4.0), 0.0, 5.0, 0.5)?;
    /// let state = vehicle.vehicle_state(&Vector2::zeros());
    /// assert_eq!((state.position, state.velocity), (Vector2::new(3.0, 4.0), Vector2::new(5.0, 0.0)));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn vehicle_state(&self, drift_velocity: &Vector2<T>) -> VehicleState<T, 2> {
        VehicleState::new(self.position, self.ground_velocity(drift_velocity))
    }
}

/// Steers a heading onto a commanded course: the course setpoint to a turn rate.
///
/// ```math
/// r = \dot{\chi}_d + k \operatorname{wrap}(\chi_d - \psi)
/// ```
///
/// The feedforward $\dot{\chi}_d$ turns with the command and the gain $k$ closes the heading
/// error, the short way round, with time constant $1 / k$. It steers the heading, not the
/// course over the ground, so in a crosswind or current the vehicle's track is off its heading
/// by the drift angle. Sampled every $\Delta t$, keep $k \Delta t < 1$.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::CourseSetpoint;
/// use orientate_examples::vehicle::HeadingAutopilot;
///
/// let autopilot = HeadingAutopilot::new(2.0_f64)?;
/// // 0.1 rad left of the command, which is turning at 0.05 rad/s.
/// let turn_rate = autopilot.turn_rate(&CourseSetpoint::new(0.1, 0.05), 0.0)?;
/// assert!((turn_rate - 0.25).abs() < 1e-15);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadingAutopilot<T: RealField + Copy> {
    gain: T,
}

impl<T: RealField + Copy> HeadingAutopilot<T> {
    /// Creates a heading autopilot.
    ///
    /// # Arguments
    ///
    /// * `gain` - The heading gain $k > 0$, in 1/s.
    ///
    /// # Returns
    ///
    /// The autopilot.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `gain` is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::HeadingAutopilot;
    ///
    /// assert_eq!(HeadingAutopilot::new(-1.0), Err(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(gain: T) -> Result<Self, GuidanceError> {
        Ok(Self { gain: positive(gain)? })
    }

    /// The heading gain.
    ///
    /// # Returns
    ///
    /// The gain $k$, in 1/s.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::HeadingAutopilot;
    ///
    /// assert_eq!(HeadingAutopilot::new(2.0)?.gain(), 2.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn gain(&self) -> T {
        self.gain
    }

    /// The turn rate that steers the heading onto the commanded course.
    ///
    /// # Arguments
    ///
    /// * `setpoint` - The commanded course $\chi_d$ and course rate $\dot{\chi}_d$.
    /// * `heading` - The current heading $\psi$.
    ///
    /// # Returns
    ///
    /// The turn rate $r$, in rad/s, before the vehicle's turn-rate limit.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the setpoint or the heading contains a NaN or
    /// $\pm\infty$, or if the turn rate overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::CourseSetpoint;
    /// use orientate_examples::vehicle::HeadingAutopilot;
    ///
    /// // From just left of pi to just right of -pi is a small turn, not nearly a full one.
    /// let autopilot = HeadingAutopilot::new(1.0)?;
    /// let turn_rate = autopilot.turn_rate(&CourseSetpoint::new(-PI + 0.1, 0.0), PI - 0.1)?;
    /// assert!((turn_rate - 0.2).abs() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn turn_rate(&self, setpoint: &CourseSetpoint<T>, heading: T) -> Result<T, GuidanceError> {
        if !setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let heading_error = wrap_angle(setpoint.course - finite(heading)?);
        finite(setpoint.course_rate + self.gain * heading_error)
    }
}

/// The velocity of the air or water over the ground, as a function of time.
///
/// # For implementors
///
/// Return [`GuidanceError::NonFinite`] for a non-finite time, and a finite velocity otherwise.
///
/// # Examples
///
/// A current that strengthens linearly:
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::vehicle::Drift;
///
/// struct RisingTide;
///
/// impl Drift for RisingTide {
///     type Scalar = f64;
///
///     fn velocity(&self, time: f64) -> Result<Vector2<f64>, GuidanceError> {
///         if !time.is_finite() {
///             return Err(GuidanceError::NonFinite);
///         }
///         Ok(Vector2::new(0.0, 0.01 * time))
///     }
/// }
///
/// assert_eq!(RisingTide.velocity(100.0)?, Vector2::new(0.0, 1.0));
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait Drift {
    /// The real scalar, `f32` or `f64`.
    type Scalar: RealField + Copy;

    /// The drift velocity at a time.
    ///
    /// # Arguments
    ///
    /// * `time` - The time $t$, in seconds.
    ///
    /// # Returns
    ///
    /// The drift velocity $w(t)$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `time` is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::{ConstantDrift, Drift};
    ///
    /// let current = ConstantDrift::new(Vector2::new(0.5, 0.0))?;
    /// assert_eq!(current.velocity(1e3)?, Vector2::new(0.5, 0.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn velocity(&self, time: Self::Scalar) -> Result<Vector2<Self::Scalar>, GuidanceError>;
}

/// A steady wind or current, $w(t) = \bar{w}$.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::vehicle::{ConstantDrift, Drift};
///
/// let current = ConstantDrift::new(Vector2::new(0.0, -1.5))?;
/// assert_eq!(current.velocity(0.0)?, current.velocity(60.0)?);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantDrift<T: RealField + Copy> {
    velocity: Vector2<T>,
}

impl<T: RealField + Copy> ConstantDrift<T> {
    /// Creates a steady drift.
    ///
    /// # Arguments
    ///
    /// * `velocity` - The drift velocity $\bar{w}$.
    ///
    /// # Returns
    ///
    /// The drift.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `velocity` contains a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::ConstantDrift;
    ///
    /// assert_eq!(ConstantDrift::new(Vector2::new(f64::NAN, 0.0)), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(velocity: Vector2<T>) -> Result<Self, GuidanceError> {
        finite_vector(&velocity)?;
        Ok(Self { velocity })
    }
}

impl<T: RealField + Copy> Drift for ConstantDrift<T> {
    type Scalar = T;

    fn velocity(&self, time: T) -> Result<Vector2<T>, GuidanceError> {
        finite(time)?;
        Ok(self.velocity)
    }
}

/// A wind or current with repeating gusts of the classic $1 - \cos$ shape.
///
/// ```math
/// w(t) = \bar{w} + g \, \frac{1 - \cos(2\pi t / T)}{2}
/// ```
///
/// Every period $T$ the drift rises smoothly from the mean $\bar{w}$ to the peak $\bar{w} + g$ at
/// $t = T / 2$ and falls back, so its average is $\bar{w} + g / 2$. It is deterministic, so a
/// test that uses it is repeatable.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate_examples::vehicle::{Drift, GustingDrift};
///
/// let wind = GustingDrift::new(Vector2::new(2.0, 0.0), Vector2::new(0.0, 3.0), 10.0)?;
/// assert_eq!(wind.velocity(0.0)?, Vector2::new(2.0, 0.0));
/// assert!((wind.velocity(5.0)? - Vector2::new(2.0, 3.0)).norm() < 1e-15);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GustingDrift<T: RealField + Copy> {
    mean: Vector2<T>,
    gust: Vector2<T>,
    period: T,
}

impl<T: RealField + Copy> GustingDrift<T> {
    /// Creates a gusting drift.
    ///
    /// # Arguments
    ///
    /// * `mean` - The drift $\bar{w}$ between gusts.
    /// * `gust` - The gust $g$ at its peak, added to the mean.
    /// * `period` - The period $T > 0$ of the gusts, in seconds.
    ///
    /// # Returns
    ///
    /// The drift.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if the period is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate_examples::vehicle::GustingDrift;
    ///
    /// assert_eq!(
    ///     GustingDrift::new(Vector2::zeros(), Vector2::new(1.0, 0.0), 0.0),
    ///     Err(GuidanceError::InvalidParameter),
    /// );
    /// ```
    pub fn new(mean: Vector2<T>, gust: Vector2<T>, period: T) -> Result<Self, GuidanceError> {
        finite_vector(&mean)?;
        finite_vector(&gust)?;
        Ok(Self {
            mean,
            gust,
            period: positive(period)?,
        })
    }
}

impl<T: RealField + Copy> Drift for GustingDrift<T> {
    type Scalar = T;

    fn velocity(&self, time: T) -> Result<Vector2<T>, GuidanceError> {
        let phase = T::two_pi() * finite(time)? / self.period;
        let shape = (T::one() - phase.cos()) / (T::one() + T::one());
        let velocity = self.mean + self.gust * shape;
        finite_vector(&velocity)?;
        Ok(velocity)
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

/// Checks that every component of `vector` is finite.
fn finite_vector<T: RealField + Copy>(vector: &Vector2<T>) -> Result<(), GuidanceError> {
    if vector.iter().all(ComplexField::is_finite) {
        Ok(())
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Wraps an angle into $(-\pi, \pi]$, using the exact floating-point remainder.
///
/// ```math
/// \operatorname{wrap}(\theta) = \theta \bmod 2\pi, \text{ shifted by } \pm 2\pi \text{ into } (-\pi, \pi]
/// ```
fn wrap_angle<T: RealField + Copy>(angle: T) -> T {
    let full_turn = T::two_pi();
    let reduced = angle % full_turn;
    if reduced <= -T::pi() {
        reduced + full_turn
    } else if reduced > T::pi() {
        reduced - full_turn
    } else {
        reduced
    }
}

/// The unnormalized sinc function, $\operatorname{sinc}(x) = \sin(x) / x$ with
/// $\operatorname{sinc}(0) = 1$.
fn sinc<T: RealField + Copy>(angle: T) -> T {
    if angle == T::zero() {
        T::one()
    } else {
        angle.sin() / angle
    }
}

#[cfg(test)]
mod tests {
    use super::{ConstantDrift, Drift, GustingDrift, HeadingAutopilot, Unicycle, sinc, wrap_angle};
    use core::f64::consts::{FRAC_PI_2, PI};
    use nalgebra::Vector2;
    use orientate::GuidanceError;
    use orientate::vehicle::path::CourseSetpoint;

    #[test]
    fn steps_are_exact_arcs_with_drift() {
        // A quarter turn at the limit from heading 0, radius 10, in a current along the first
        // axis: the arc ends at (10, 10), carried 2 * pi m on by the current.
        let mut vehicle = Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5).unwrap();
        let duration = FRAC_PI_2 / 0.5;
        vehicle.step(3.0, &Vector2::new(2.0, 0.0), duration).unwrap();
        assert!((vehicle.position() - Vector2::new(10.0 + 2.0 * duration, 10.0)).norm() < 1e-12);
        assert!((vehicle.heading() - FRAC_PI_2).abs() < 1e-15);
        // Many small steps of the same arc agree with one large one.
        let mut stepped = Unicycle::new(Vector2::zeros(), 0.0, 5.0, 0.5).unwrap();
        for _ in 0..1000 {
            stepped.step(-0.5, &Vector2::zeros(), duration / 1000.0).unwrap();
        }
        assert!((stepped.position() - Vector2::new(10.0, -10.0)).norm() < 1e-10);
        // The heading wraps.
        let mut spinning = Unicycle::new(Vector2::zeros(), 3.0, 1.0, 1.0).unwrap();
        spinning.step(1.0, &Vector2::zeros(), 1.0).unwrap();
        assert!((spinning.heading() - (4.0 - 2.0 * PI)).abs() < 1e-15);
    }

    #[test]
    fn rejected_steps_change_nothing() {
        let mut vehicle = Unicycle::new(Vector2::new(1e308, 0.0), 0.0, 1e308, 1.0).unwrap();
        let before = vehicle;
        for (turn_rate, drift, time_step, expected) in [
            (f64::NAN, Vector2::zeros(), 1.0, GuidanceError::NonFinite),
            (0.0, Vector2::new(0.0, f64::INFINITY), 1.0, GuidanceError::NonFinite),
            (0.0, Vector2::zeros(), f64::NAN, GuidanceError::NonFinite),
            (0.0, Vector2::zeros(), -1.0, GuidanceError::InvalidParameter),
            // The new position overflows.
            (0.0, Vector2::zeros(), 1.0, GuidanceError::NonFinite),
        ] {
            assert_eq!(vehicle.step(turn_rate, &drift, time_step), Err(expected));
            assert_eq!(vehicle, before);
        }
        assert_eq!(
            Unicycle::new(Vector2::new(f64::NAN, 0.0), 0.0, 1.0, 1.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            Unicycle::new(Vector2::zeros(), 0.0, 1.0, 0.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(vehicle.speed(), 1e308);
        assert_eq!(vehicle.max_turn_rate(), 1.0);
    }

    #[test]
    fn autopilot_turns_the_short_way_with_feedforward() {
        let autopilot = HeadingAutopilot::new(0.5).unwrap();
        assert_eq!(autopilot.gain(), 0.5);
        let turn_rate = autopilot
            .turn_rate(&CourseSetpoint::new(PI - 0.1, 0.0), -PI + 0.1)
            .unwrap();
        assert!((turn_rate + 0.1).abs() < 1e-12);
        assert_eq!(
            autopilot.turn_rate(&CourseSetpoint::new(0.0, f64::NAN), 0.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            autopilot.turn_rate(&CourseSetpoint::new(0.0, 0.0), f64::INFINITY),
            Err(GuidanceError::NonFinite)
        );
        let steep = HeadingAutopilot::new(f64::MAX).unwrap();
        assert_eq!(
            steep.turn_rate(&CourseSetpoint::new(3.0, 0.0), 0.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(HeadingAutopilot::new(f64::NAN), Err(GuidanceError::NonFinite));
    }

    #[test]
    fn drifts_are_steady_or_gust_periodically() {
        let current = ConstantDrift::new(Vector2::new(1.0, -1.0)).unwrap();
        assert_eq!(current.velocity(f64::NAN), Err(GuidanceError::NonFinite));
        let wind = GustingDrift::new(Vector2::new(1.0, 0.0), Vector2::new(0.0, 2.0), 4.0).unwrap();
        assert!((wind.velocity(1.0).unwrap() - Vector2::new(1.0, 1.0)).norm() < 1e-15);
        assert!((wind.velocity(4.0).unwrap() - Vector2::new(1.0, 0.0)).norm() < 1e-15);
        assert!((wind.velocity(6.0).unwrap() - Vector2::new(1.0, 2.0)).norm() < 1e-15);
        assert_eq!(wind.velocity(f64::INFINITY), Err(GuidanceError::NonFinite));
        let huge = GustingDrift::new(Vector2::new(f64::MAX, 0.0), Vector2::new(f64::MAX, 0.0), 1.0).unwrap();
        assert_eq!(huge.velocity(0.5), Err(GuidanceError::NonFinite));
        assert_eq!(
            GustingDrift::new(Vector2::zeros(), Vector2::new(f64::NAN, 0.0), 1.0),
            Err(GuidanceError::NonFinite)
        );
    }

    #[test]
    fn helpers_wrap_and_stay_continuous() {
        assert!((wrap_angle(-PI) - PI).abs() < 1e-15);
        assert!((wrap_angle(3.0 * PI) - PI).abs() < 1e-12 || (wrap_angle(3.0 * PI) + PI).abs() < 1e-12);
        assert!(wrap_angle(f64::MAX).abs() <= PI);
        assert_eq!(sinc(0.0), 1.0);
        assert!((sinc(FRAC_PI_2) - 2.0 / PI).abs() < 1e-15);
    }
}
