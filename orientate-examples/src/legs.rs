//! Flying a mission leg by leg, stopping at every waypoint, in any configuration space.
//!
//! A [`Sequencer`] knows which leg is active and a [`Sampler`] plays one segment. [`LegFollower`]
//! joins them: each new leg becomes the fastest [`LinearSegment`] within per-axis limits. It is
//! written once over [`Configuration`], so the arm, the attitude and the planar-pose examples all
//! run it.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{Guidance, GuidanceError, Mission, SwitchingRule, Waypoint};
//! use orientate_examples::legs::LegFollower;
//!
//! let goal = Vector2::new(1.0, 2.0);
//! let mission = Mission::<Vector2<f64>, 4>::from_waypoints(&[Waypoint::new(goal, 0.01)?])?;
//! let mut law = LegFollower::new(mission, SwitchingRule::AcceptanceRadius, Vector2::repeat(1.0), Vector2::repeat(2.0))?;
//! // A plant that follows perfectly.
//! let mut position = Vector2::zeros();
//! while !law.is_complete() {
//!     position = law.update(&position, 0.01)?.position;
//! }
//! assert!((position - goal).norm() <= 0.01);
//! # Ok::<(), GuidanceError>(())
//! ```

use estimate::manifold::{Manifold, Tangent};
use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, Owned, RealField};
use orientate::time_scaling::Trapezoidal;
use orientate::{
    Configuration, Guidance, GuidanceError, LinearSegment, Mission, Progress, Sampler, Sequencer, Setpoint,
    SwitchingRule,
};

/// A leg being flown: its waypoint's index and the playback of its segment.
type Leg<C> = (usize, Sampler<LinearSegment<C, Trapezoidal<<C as Manifold>::Scalar>>>);

/// A mission flown as one limited, rest-to-rest segment per leg.
///
/// Each update reads the configuration $q$ and returns the setpoint of the active leg's segment.
/// A leg starts once the sequencer has moved on and the previous segment has come to rest, so the
/// commanded velocity never steps. During a hold, and once the mission is complete, the finished
/// segment keeps commanding its waypoint.
///
/// # Examples
///
/// The same law on orientations:
///
/// ```
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::Vector3;
/// use orientate::{Guidance, GuidanceError, Mission, SwitchingRule, Waypoint};
/// use orientate_examples::legs::LegFollower;
///
/// let yawed: So3<f64, Right> = So3::from_axis_radians(&Vector3::z_axis(), 1.0);
/// let mission = Mission::<So3<f64, Right>, 4>::from_waypoints(&[Waypoint::new(yawed, 0.01)?])?;
/// let limits = (Vector3::repeat(0.5), Vector3::repeat(1.0));
/// let mut law = LegFollower::new(mission, SwitchingRule::AcceptanceRadius, limits.0, limits.1)?;
/// let setpoint = law.update(&So3::identity(), 0.01)?;
/// assert_eq!(setpoint.velocity, Vector3::zeros());
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone)]
pub struct LegFollower<C: Configuration, const CAP: usize>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    sequencer: Sequencer<C, CAP>,
    max_velocity: Tangent<C>,
    max_acceleration: Tangent<C>,
    leg: Option<Leg<C>>,
}

impl<C: Configuration, const CAP: usize> Copy for LegFollower<C, CAP>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Owned<C::Scalar, C::Dim>: Copy,
{
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> LegFollower<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Creates the law, before its first update.
    ///
    /// # Arguments
    ///
    /// * `mission` - The waypoints, at least one.
    /// * `switching_rule` - When a waypoint counts as reached.
    /// * `max_velocity` - The limit $v_{\max,j} > 0$ on each $|\dot{q}_j|$.
    /// * `max_acceleration` - The limit $a_{\max,j} > 0$ on each $|\ddot{q}_j|$.
    ///
    /// # Returns
    ///
    /// The law. The limits are checked when the first leg is planned.
    ///
    /// # Errors
    ///
    /// As [`Sequencer::new`], for an empty mission.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, SwitchingRule};
    /// use orientate_examples::legs::LegFollower;
    ///
    /// let empty = Mission::<Vector1<f64>, 4>::new();
    /// let law = LegFollower::new(empty, SwitchingRule::AcceptanceRadius, Vector1::new(1.0), Vector1::new(1.0));
    /// assert_eq!(law.err(), Some(GuidanceError::InvalidParameter));
    /// ```
    pub fn new(
        mission: Mission<C, CAP>,
        switching_rule: SwitchingRule,
        max_velocity: Tangent<C>,
        max_acceleration: Tangent<C>,
    ) -> Result<Self, GuidanceError> {
        Ok(Self {
            sequencer: Sequencer::new(mission, switching_rule)?,
            max_velocity,
            max_acceleration,
            leg: None,
        })
    }

    /// Where the sequencer is in the mission.
    ///
    /// # Returns
    ///
    /// The progress at the last update, or `None` before the first.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, SwitchingRule, Waypoint};
    /// use orientate_examples::legs::LegFollower;
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// let law = LegFollower::new(mission, SwitchingRule::AcceptanceRadius, Vector1::new(1.0), Vector1::new(1.0))?;
    /// assert_eq!(law.progress(), None);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn progress(&self) -> Option<Progress<C>> {
        self.sequencer.progress()
    }

    /// Whether every waypoint has been reached and held.
    ///
    /// # Returns
    ///
    /// `true` once the mission is complete.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, SwitchingRule, Waypoint};
    /// use orientate_examples::legs::LegFollower;
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// let law = LegFollower::new(mission, SwitchingRule::AcceptanceRadius, Vector1::new(1.0), Vector1::new(1.0))?;
    /// assert!(!law.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn is_complete(&self) -> bool {
        self.sequencer.is_complete()
    }
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Guidance for LegFollower<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
    Owned<T, C::Dim>: Copy,
{
    type Scalar = T;
    type State = C;
    type Setpoint = Setpoint<C>;

    // --8<-- [start:update]
    fn update(&mut self, configuration: &C, time_step: T) -> Result<Setpoint<C>, GuidanceError> {
        // Work on a copy, so an error part-way leaves the law as it was.
        let mut next = *self;
        let progress = next.sequencer.update(configuration, time_step)?;
        if let Progress::Moving { index, start, waypoint } = progress {
            // Every segment starts from rest, so let the previous one finish first.
            let ready = next
                .leg
                .as_ref()
                .is_none_or(|(active, sampler)| *active != index && sampler.is_complete());
            if ready {
                let goal = *waypoint.configuration();
                let segment = LinearSegment::trapezoidal(start, goal, next.max_velocity, next.max_acceleration)?;
                next.leg = Some((index, Sampler::new(segment)));
            }
        }
        let setpoint = match next.leg.as_mut() {
            Some((_, sampler)) => sampler.update(&(), time_step)?,
            // Reached the first waypoint, or aborted, before any leg was flown.
            None => Setpoint::hold(*progress.target()),
        };
        *self = next;
        Ok(setpoint)
    }
    // --8<-- [end:update]

    fn reset(&mut self) {
        self.sequencer.reset();
        self.leg = None;
    }
}

#[cfg(test)]
mod tests {
    use super::LegFollower;
    use nalgebra::Vector2;
    use orientate::{Guidance, GuidanceError, Mission, SwitchingRule, Waypoint};

    const TIME_STEP: f64 = 0.01;

    fn law() -> LegFollower<Vector2<f64>, 4> {
        let mission = Mission::from_waypoints(&[
            Waypoint::builder(Vector2::new(1.0, 0.0), 0.01)
                .hold_time(0.5)
                .build()
                .unwrap(),
            Waypoint::new(Vector2::new(1.0, 2.0), 0.01).unwrap(),
        ])
        .unwrap();
        LegFollower::new(
            mission,
            SwitchingRule::AcceptanceRadius,
            Vector2::repeat(1.0),
            Vector2::repeat(2.0),
        )
        .unwrap()
    }

    #[test]
    fn velocity_never_steps_and_every_leg_is_flown() {
        let mut law = law();
        let mut position = Vector2::zeros();
        let mut last_velocity = Vector2::zeros();
        let mut steps = 0_u32;
        while !law.is_complete() {
            let setpoint = law.update(&position, TIME_STEP).unwrap();
            // At most one step at the acceleration limit.
            assert!((setpoint.velocity - last_velocity).amax() <= 2.0 * TIME_STEP + 1e-12);
            last_velocity = setpoint.velocity;
            position = setpoint.position;
            steps += 1;
            assert!(steps < 2000);
        }
        assert!((position - Vector2::new(1.0, 2.0)).norm() <= 0.01);
        // 1.5 s and 2.5 s of motion, and the hold.
        let elapsed = f64::from(steps) * TIME_STEP;
        assert!((elapsed - 4.5).abs() < 0.2, "{elapsed}");
    }

    #[test]
    fn a_failed_update_changes_nothing_and_reset_starts_over() {
        let mut law = law();
        law.update(&Vector2::zeros(), TIME_STEP).unwrap();
        let before = format!("{law:?}");
        assert_eq!(
            law.update(&Vector2::new(f64::NAN, 0.0), TIME_STEP),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(law.update(&Vector2::zeros(), 0.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(format!("{law:?}"), before);
        law.reset();
        assert_eq!(law.progress(), None);
    }
}
