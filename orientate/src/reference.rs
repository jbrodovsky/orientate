//! Time-indexed references and the guidance law that samples them.
//!
//! A [`Reference`] is a setpoint as a function of time, $r(t)$ for $t \in [0, T]$: a generated
//! [`LinearSegment`](crate::LinearSegment), or anything else that can say where the system
//! should be at time $t$. [`Sampler`] is the [`Guidance`] law that runs one: it keeps the clock
//! and returns $r(t_k)$ at each update,
//!
//! ```math
//! t_0 = 0, \qquad t_k = t_{k-1} + \Delta t_k, \qquad s_k = r\left( \min(t_k, T) \right)
//! ```
//!
//! so a controller tracks the setpoint with its velocity and acceleration feedforward. The law
//! is open loop: it reads no state, and holds the reference's end at rest once $t_k \ge T$.
//!
//! # Examples
//!
//! A minimum-jerk move of two joints over two seconds, sampled every 10 ms:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{Guidance, GuidanceError, LinearSegment, Sampler};
//!
//! let segment = LinearSegment::minimum_jerk(Vector2::zeros(), Vector2::new(1.0, -0.5), 2.0)?;
//! let mut sampler = Sampler::new(segment);
//! let mut setpoint = sampler.update(&(), 0.01)?;
//! assert_eq!(setpoint.position, Vector2::zeros());
//! for _ in 0..300 {
//!     setpoint = sampler.update(&(), 0.01)?;
//! }
//! assert!(sampler.is_complete());
//! assert_eq!(setpoint.position, Vector2::new(1.0, -0.5));
//! assert_eq!(setpoint.velocity, Vector2::zeros());
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::RealField;

use crate::validate::positive;
use crate::{Guidance, GuidanceError};

/// A setpoint as a function of time, $r(t)$ for $t \in [0, T]$.
///
/// # For implementors
///
/// - `duration` is finite and $\ge 0$.
/// - `sample` returns [`GuidanceError::NonFinite`] for a NaN or $\pm\infty$ time, and a finite
///   setpoint within the reference's limits for every finite time.
/// - Outside $[0, T)$ it holds still: the start configuration at rest for $t < 0$, and the end
///   configuration at rest for $t \ge T$. A reference that ends in motion therefore stops at
///   $T$, rather than commanding a velocity at a fixed position. One that starts in motion, such
///   as a replan from the current state, keeps that velocity at $t = 0$.
///
/// # Examples
///
/// A reference that ramps one axis at a constant rate $v$ for $T$ seconds,
/// $r(t) = v \min(\max(t, 0), T)$:
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{GuidanceError, Reference, Setpoint};
///
/// struct Ramp {
///     rate: f64,
///     duration: f64,
/// }
///
/// impl Reference for Ramp {
///     type Scalar = f64;
///     type Setpoint = Setpoint<Vector1<f64>>;
///
///     fn duration(&self) -> f64 {
///         self.duration
///     }
///
///     fn sample(&self, time: f64) -> Result<Setpoint<Vector1<f64>>, GuidanceError> {
///         if !time.is_finite() {
///             return Err(GuidanceError::NonFinite);
///         }
///         let held_time = time.clamp(0.0, self.duration);
///         let moving = (0.0..self.duration).contains(&time);
///         let velocity = if moving { self.rate } else { 0.0 };
///         Ok(Setpoint::new(Vector1::new(self.rate * held_time), Vector1::new(velocity), Vector1::zeros()))
///     }
/// }
///
/// let ramp = Ramp { rate: 2.0, duration: 3.0 };
/// assert_eq!(ramp.sample(1.0)?.position.x, 2.0);
/// assert_eq!(ramp.sample(10.0)?, Setpoint::hold(Vector1::new(6.0)));
/// # Ok::<(), GuidanceError>(())
/// ```
pub trait Reference {
    /// The real scalar, `f32` or `f64`.
    type Scalar: RealField + Copy;
    /// What the reference produces at each time.
    ///
    /// [`Setpoint`](crate::Setpoint) for references in configuration space.
    type Setpoint;

    /// The time from the start of the reference to its end.
    ///
    /// # Returns
    ///
    /// The duration $T \ge 0$, in seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use orientate::{GuidanceError, LinearSegment, Reference};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector3::zeros(), Vector3::new(1.0, 2.0, 3.0), 4.0)?;
    /// assert_eq!(segment.duration(), 4.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn duration(&self) -> Self::Scalar;

    /// Evaluates the reference at a time.
    ///
    /// # Arguments
    ///
    /// * `time` - The time $t$ since the start of the reference, in seconds.
    ///
    /// # Returns
    ///
    /// The setpoint $r(t)$: the start at rest before $t = 0$, the end at rest from $t = T$ on.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `time` is a NaN or $\pm\infty$, or if the setpoint is not
    /// finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, LinearSegment, Reference};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(2.0), 1.0)?;
    /// assert_eq!(segment.sample(0.5)?.position.x, 1.0);
    /// assert_eq!(segment.sample(f64::NAN), Err(GuidanceError::NonFinite));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    fn sample(&self, time: Self::Scalar) -> Result<Self::Setpoint, GuidanceError>;
}

/// The guidance law that plays a [`Reference`] back in time.
///
/// The first update after [`Sampler::new`] or [`Guidance::reset`] returns $r(0)$: there is no
/// previous update, so its time step is checked but not added to the clock. Each later update
/// advances the clock by its time step $\Delta t_k$ and returns $r(t_k)$. The clock stops at
/// $T$, so it never overflows and the end is held at rest for as long as the law runs.
///
/// The law reads no state (`State = ()`); close the loop in the controller that tracks the
/// setpoint.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{Guidance, GuidanceError, LinearSegment, Reference, Sampler};
///
/// let segment = LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(1.0), 1.0)?;
/// let mut sampler = Sampler::new(segment);
/// sampler.update(&(), 0.25)?; // r(0)
/// let setpoint = sampler.update(&(), 0.25)?; // r(0.25)
/// assert_eq!(setpoint, segment.sample(0.25)?);
/// assert_eq!(sampler.update(&(), 0.0), Err(GuidanceError::InvalidParameter));
/// assert_eq!(sampler.elapsed(), 0.25);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampler<R: Reference> {
    reference: R,
    /// The time $t_k$ of the last update and the rounding error $c_k$ its compensated sum
    /// carries (see [`compensated_sum`]), or `None` before the first.
    clock: Option<(R::Scalar, R::Scalar)>,
}

impl<T: RealField + Copy, R: Reference<Scalar = T>> Sampler<R> {
    /// Creates a sampler at the start of a reference.
    ///
    /// # Arguments
    ///
    /// * `reference` - The reference $r(t)$ to play back.
    ///
    /// # Returns
    ///
    /// The sampler, before its first update.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, LinearSegment, Sampler};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector2::zeros(), Vector2::new(1.0, 1.0), 2.0)?;
    /// let sampler = Sampler::new(segment);
    /// assert_eq!(sampler.elapsed(), 0.0);
    /// assert!(!sampler.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn new(reference: R) -> Self {
        Self { reference, clock: None }
    }

    /// The reference being played back.
    ///
    /// # Returns
    ///
    /// The reference $r(t)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, LinearSegment, Reference, Sampler};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(1.0), 3.0)?;
    /// assert_eq!(Sampler::new(segment).reference().duration(), 3.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn reference(&self) -> &R {
        &self.reference
    }

    /// The time of the last update.
    ///
    /// # Returns
    ///
    /// $\min(t_k, T)$ in seconds, or zero before the first update.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{Guidance, GuidanceError, LinearSegment, Sampler};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(1.0), 1.0)?;
    /// let mut sampler = Sampler::new(segment);
    /// sampler.update(&(), 0.5)?;
    /// sampler.update(&(), 5.0)?;
    /// assert_eq!(sampler.elapsed(), 1.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn elapsed(&self) -> T {
        self.clock.map_or_else(T::zero, |(elapsed, _)| elapsed)
    }

    /// Checks whether the clock has reached the end of the reference.
    ///
    /// # Returns
    ///
    /// `true` once an update has been made at $t_k \ge T$; the end is then held at rest.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{Guidance, GuidanceError, LinearSegment, Sampler};
    ///
    /// let segment = LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(1.0), 1.0)?;
    /// let mut sampler = Sampler::new(segment);
    /// sampler.update(&(), 0.5)?; // r(0)
    /// sampler.update(&(), 0.5)?; // r(0.5)
    /// assert!(!sampler.is_complete());
    /// sampler.update(&(), 0.5)?; // r(1), the end
    /// assert!(sampler.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn is_complete(&self) -> bool {
        self.clock
            .is_some_and(|(elapsed, _)| elapsed >= self.reference.duration())
    }
}

impl<T: RealField + Copy, R: Reference<Scalar = T>> Guidance for Sampler<R> {
    type Scalar = T;
    type State = ();
    type Setpoint = R::Setpoint;

    /// Advances the clock, $t_k = \min(t_{k-1} + \Delta t_k, T)$ with $t_0 = 0$ on the first
    /// update, and returns $r(t_k)$. The sum is compensated, so a long reference in `f32` neither
    /// drifts nor stalls short of $T$. The clock is committed only once the sample succeeds.
    fn update(&mut self, _state: &(), time_step: T) -> Result<R::Setpoint, GuidanceError> {
        let time_step = positive(time_step)?;
        let duration = self.reference.duration();
        let clock = match self.clock {
            None => (T::zero(), T::zero()),
            Some((elapsed, rounding_error)) => {
                let (sum, rounding_error) = compensated_sum(elapsed, time_step, rounding_error);
                // At $T$ the carried error no longer matters; dropping it means a step that
                // overflows the sum can't leave a non-finite error behind.
                if sum < duration {
                    (sum, rounding_error)
                } else {
                    (duration, T::zero())
                }
            }
        };
        let setpoint = self.reference.sample(clock.0)?;
        self.clock = Some(clock);
        Ok(setpoint)
    }

    fn reset(&mut self) {
        self.clock = None;
    }
}

/// Adds a time step to a running sum, carrying each addition's rounding error into the next
/// (Kahan summation).
///
/// ```math
/// y = \Delta t - c, \qquad
/// (t', c') = \begin{cases} \left( t + y, \; (t' - t) - y \right) & y > 0 \\
///   (t, \; -y) & y \le 0 \end{cases}
/// ```
///
/// $c$ is how far the sum is ahead of the exact one. A step no larger than $c$ would move the
/// sum backward, so the sum holds and the step is taken off $c$ instead: the clock never runs
/// backward. With $y > 0$, $t + y \ge t$ in floating point, so it never does then either.
///
/// A plain sum $t + \Delta t$ rounds every step to the spacing of floats near $t$: in `f32` at
/// 1 kHz an hour of steps sums to about 3530 s, and from $t = 2^{15}$ s on, $t + 0.001 = t$, so
/// the sum stops. The compensated sum stays within a rounding of the exact one, and once the
/// carried error $c$ reaches a step's worth it is added in. `Sampler`'s clock and `Sequencer`'s
/// hold timer both use it.
///
/// Returns $(t', c')$.
pub(crate) fn compensated_sum<T: RealField + Copy>(elapsed: T, time_step: T, rounding_error: T) -> (T, T) {
    let corrected_step = time_step - rounding_error;
    if corrected_step <= T::zero() {
        return (elapsed, -corrected_step);
    }
    let sum = elapsed + corrected_step;
    (sum, (sum - elapsed) - corrected_step)
}

#[cfg(test)]
mod tests {
    use super::{Reference, Sampler, compensated_sum};
    use crate::{Guidance, GuidanceError, LinearSegment, Setpoint};
    use nalgebra::{SVector, Vector1, Vector2};

    fn segment() -> LinearSegment<SVector<f64, 2>, crate::time_scaling::MinimumJerk<f64>> {
        LinearSegment::minimum_jerk(Vector2::new(1.0, 2.0), Vector2::new(3.0, -2.0), 1.0).unwrap()
    }

    #[test]
    fn first_update_is_the_start_then_the_clock_advances() {
        let mut sampler = Sampler::new(segment());
        assert_eq!(
            sampler.update(&(), 0.1).unwrap(),
            Setpoint::hold(Vector2::new(1.0, 2.0))
        );
        assert_eq!(sampler.elapsed(), 0.0);
        for step in 1..=4_u8 {
            let setpoint = sampler.update(&(), 0.1).unwrap();
            let time = sampler.elapsed();
            assert!((time - 0.1 * f64::from(step)).abs() < 1e-12);
            assert_eq!(setpoint, segment().sample(time).unwrap());
        }
    }

    #[test]
    fn compensated_sum_neither_drifts_nor_stalls_in_f32() {
        // One hour at 1 kHz: a plain f32 sum reaches only about 3530 s.
        let (mut elapsed, mut rounding_error) = (0.0_f32, 0.0_f32);
        for _ in 0..3_600_000_u32 {
            (elapsed, rounding_error) = compensated_sum(elapsed, 0.001, rounding_error);
        }
        assert!((elapsed - 3600.0).abs() < 0.01, "{elapsed}");
        // Past 2^15 s a plain sum stops, since 32768 + 0.001 rounds to 32768.
        let (mut elapsed, mut rounding_error) = (32768.0_f32, 0.0_f32);
        for _ in 0..10_000_u32 {
            (elapsed, rounding_error) = compensated_sum(elapsed, 0.001, rounding_error);
        }
        assert!((elapsed - 32778.0).abs() < 0.01, "{elapsed}");
    }

    #[test]
    fn compensated_sum_never_runs_backward() {
        // Two large steps leave the sum ahead of the exact one; a step smaller than that lead
        // must hold the sum, not take it back.
        let (mut elapsed, mut rounding_error) = (0.0_f64, 0.0_f64);
        for time_step in [
            1.112_536_929_253_600_7e-308,
            188_464.547_750_700_76,
            489_849.234_963_773_1,
        ] {
            (elapsed, rounding_error) = compensated_sum(elapsed, time_step, rounding_error);
        }
        assert!(rounding_error > 0.0, "{rounding_error}");
        let before = elapsed;
        (elapsed, rounding_error) = compensated_sum(elapsed, 1.112_536_929_253_600_7e-308, rounding_error);
        assert_eq!(elapsed, before);
        assert!(rounding_error > 0.0);
        // Steps then catch up with the lead before the sum moves on.
        let mut previous = elapsed;
        for _ in 0..1000_u32 {
            (elapsed, rounding_error) = compensated_sum(elapsed, 1e-12, rounding_error);
            assert!(elapsed >= previous);
            previous = elapsed;
        }
    }

    #[test]
    fn f32_clock_keeps_time() {
        // 100 s of 1 ms steps: a plain f32 clock would read about 99.96 s.
        let segment = LinearSegment::minimum_jerk(Vector1::new(0.0_f32), Vector1::new(1.0), 1000.0).unwrap();
        let mut sampler = Sampler::new(segment);
        for _ in 0..=100_000_u32 {
            sampler.update(&(), 0.001).unwrap();
        }
        assert!((sampler.elapsed() - 100.0).abs() < 1e-3, "{}", sampler.elapsed());
        // A step that overflows the sum clamps at the end and leaves the clock usable.
        assert_eq!(
            sampler.update(&(), f32::MAX).unwrap(),
            Setpoint::hold(Vector1::new(1.0))
        );
        assert_eq!(
            sampler.update(&(), f32::MAX).unwrap(),
            Setpoint::hold(Vector1::new(1.0))
        );
        assert!(sampler.is_complete());
    }

    #[test]
    fn clock_stops_at_the_end_and_holds_the_goal() {
        let mut sampler = Sampler::new(segment());
        sampler.update(&(), 0.1).unwrap();
        assert!(!sampler.is_complete());
        let held = sampler.update(&(), f64::MAX).unwrap();
        assert_eq!(held, Setpoint::hold(Vector2::new(3.0, -2.0)));
        assert_eq!(sampler.elapsed(), 1.0);
        assert!(sampler.is_complete());
        assert_eq!(sampler.update(&(), f64::MAX).unwrap(), held);
        assert_eq!(sampler.elapsed(), 1.0);
    }

    #[test]
    fn bad_time_steps_change_nothing() {
        let mut sampler = Sampler::new(segment());
        let fresh = sampler;
        for (time_step, expected) in [
            (0.0, GuidanceError::InvalidParameter),
            (-1.0, GuidanceError::InvalidParameter),
            (f64::NAN, GuidanceError::NonFinite),
            (f64::INFINITY, GuidanceError::NonFinite),
        ] {
            assert_eq!(sampler.update(&(), time_step), Err(expected));
            assert_eq!(sampler, fresh);
            sampler.update(&(), 0.3).unwrap();
            sampler.update(&(), 0.3).unwrap();
            let running = sampler;
            assert_eq!(sampler.update(&(), time_step), Err(expected));
            assert_eq!(sampler, running);
            sampler.reset();
        }
    }

    #[test]
    fn reset_returns_to_the_start() {
        let mut sampler = Sampler::new(segment());
        sampler.update(&(), 0.5).unwrap();
        sampler.update(&(), 0.5).unwrap();
        sampler.reset();
        assert_eq!(sampler, Sampler::new(segment()));
        assert_eq!(
            sampler.update(&(), 0.5).unwrap(),
            Setpoint::hold(Vector2::new(1.0, 2.0))
        );
    }

    #[test]
    fn works_in_f32() {
        let segment = LinearSegment::minimum_jerk(Vector1::new(0.0_f32), Vector1::new(1.0), 1.0).unwrap();
        let mut sampler = Sampler::new(segment);
        sampler.update(&(), 0.5).unwrap();
        let middle = sampler.update(&(), 0.5).unwrap();
        assert!((middle.position.x - 0.5).abs() < 1e-6);
        assert!(sampler.reference().duration() > 0.0);
    }
}
