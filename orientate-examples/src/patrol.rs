//! Mission guidance for a vehicle that can't stop: legs, loiters and a limited course rate.
//!
//! [`PatrolGuidance`] wires four parts of orientate together: a [`Sequencer`] walks the mission, a
//! path-following law steers along each leg, a [`Loiter`] counts the turns flown at a waypoint
//! with a hold, and a [`CourseRateLimiter`] smooths the jumps in between. It is `no_std`, never
//! allocates and is generic over the scalar and the path law, so the desktop example compares four
//! laws in `f64` and the firmware runs one in `f32` from this same code.
//!
//! [`Patrol`] closes the loop around it with the simulated vehicle and wind both of them use.
//!
//! # Examples
//!
//! ```
//! use orientate::GuidanceError;
//! use orientate::vehicle::path::LineOfSight;
//! use orientate_examples::patrol::{AutopilotHold, Patrol};
//!
//! let mut patrol = Patrol::new(LineOfSight::new(30.0_f64)?, AutopilotHold::Heading)?;
//! let sample = patrol.step()?;
//! assert_eq!(sample.time, 0.0);
//! assert!(!patrol.is_complete());
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{RealField, Vector2, convert};
use orientate::vehicle::path::{
    CourseRateLimiter, CourseSetpoint, Line, Loiter, LoiterLimit, LoiterProgress, Orbit, PathState,
};
use orientate::vehicle::{Turn, VehicleState};
use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};

use crate::vehicle::{Drift, GustingDrift, HeadingAutopilot, Unicycle};

/// The waypoints a patrol mission has room for.
pub const CAPACITY: usize = 8;
/// The control period of the scenario, in seconds.
pub const TIME_STEP: f64 = 0.02;
/// The vehicle's airspeed in the scenario, in m/s.
pub const SPEED: f64 = 10.0;
/// The acceptance radius of every waypoint in the scenario, in meters.
pub const ACCEPTANCE_RADIUS: f64 = 15.0;
/// The steady part of the scenario's wind, in m/s.
pub const MEAN_WIND: (f64, f64) = (1.0, 2.0);
/// The gust added to the mean wind at its peak, in m/s.
pub const GUST: (f64, f64) = (0.0, 1.5);
/// The time from one gust to the next, in seconds.
pub const GUST_PERIOD: f64 = 30.0;

/// How a patrol holds at a waypoint: the circle it flies and how often.
///
/// # Examples
///
/// ```
/// use orientate::vehicle::Turn;
/// use orientate_examples::patrol::Holding;
///
/// let holding = Holding { radius: 60.0, turn: Turn::Positive, turns: 2.0 };
/// assert_eq!(holding.turns, 2.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Holding<T: RealField + Copy> {
    /// The radius of the circle, in meters.
    pub radius: T,
    /// The direction to circle in.
    pub turn: Turn,
    /// The number of turns that ends a hold, unless the waypoint's hold time ends it first.
    pub turns: T,
}

/// What a patrol commands, and why.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::Guidance;
/// use orientate::vehicle::VehicleState;
/// use orientate::vehicle::path::LineOfSight;
/// use orientate_examples::patrol::scenario;
///
/// let mut guidance = scenario(LineOfSight::new(30.0_f64)?)?;
/// let setpoint = guidance.update(&VehicleState::new(Vector2::zeros(), Vector2::new(10.0, 0.0)), 0.02)?;
/// assert_eq!(setpoint.course.course, 0.0);
/// assert_eq!(setpoint.cross_track_error, 0.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatrolSetpoint<T: RealField + Copy> {
    /// The course to steer, within the course-rate limit.
    pub course: CourseSetpoint<T>,
    /// The cross-track error $e$ from the leg or the circle being flown.
    pub cross_track_error: T,
    /// Where the mission is.
    pub progress: Progress<Vector2<T>>,
}

/// The path a patrol is on: a leg of the mission, or the circle at a waypoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Active {
    /// Leg `index`.
    Leg(usize),
    /// The circle at waypoint `index`.
    Hold(usize),
    /// The circle flown once the mission is over.
    Finished,
}

// --8<-- [start:guidance]
/// Guidance for a mission of legs and loiters, generic over the path-following law `G`.
///
/// - Moving: follow the line of the active leg.
/// - Holding: circle the waypoint until the turns are flown, or its hold time is up.
/// - Complete or aborted: circle the last waypoint or the abort position, since the vehicle can't
///   stop.
///
/// The path law is reset whenever the path changes, so an integral learned on one leg is not
/// carried to the next. The rate limiter is not, so the jump in course is still smoothed.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::VectorField;
/// use orientate_examples::patrol::scenario;
///
/// let guidance = scenario(VectorField::new(1.0_f32, 0.05)?)?;
/// assert!(!guidance.is_complete());
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PatrolGuidance<T: RealField + Copy, G> {
    sequencer: Sequencer<Vector2<T>, CAPACITY>,
    law: G,
    limiter: CourseRateLimiter<T>,
    holding: Holding<T>,
    loiter: Option<Loiter<T>>,
    active: Option<Active>,
}
// --8<-- [end:guidance]

impl<T: RealField + Copy, G> PatrolGuidance<T, G> {
    /// Creates the guidance, before its first update.
    ///
    /// # Arguments
    ///
    /// * `mission` - The waypoints, at least one. A waypoint with a hold time is circled.
    /// * `law` - The path-following law.
    /// * `max_course_rate` - The limit on the commanded course rate, $> 0$, in rad/s.
    /// * `holding` - How to circle a waypoint.
    ///
    /// # Returns
    ///
    /// The guidance. A waypoint also counts as reached once the vehicle passes it.
    ///
    /// # Errors
    ///
    /// As [`Sequencer::new`] for the mission, [`CourseRateLimiter::new`] for the rate, and
    /// [`Orbit::new`] and [`Loiter::new`] for the holding circle.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::LineOfSight;
    /// use orientate::{GuidanceError, Mission, Waypoint};
    /// use orientate_examples::patrol::{Holding, PatrolGuidance};
    ///
    /// let mission = Mission::from_waypoints(&[Waypoint::new(Vector2::new(100.0, 0.0), 10.0)?])?;
    /// let holding = Holding { radius: 50.0, turn: Turn::Positive, turns: 1.0 };
    /// let guidance = PatrolGuidance::new(mission, LineOfSight::new(20.0)?, 0.5, holding)?;
    /// assert!(!guidance.is_complete());
    /// let no_circle = Holding { radius: 0.0, ..holding };
    /// let rejected = PatrolGuidance::new(mission, LineOfSight::new(20.0)?, 0.5, no_circle);
    /// assert_eq!(rejected.err(), Some(GuidanceError::InvalidParameter));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(
        mission: Mission<Vector2<T>, CAPACITY>,
        law: G,
        max_course_rate: T,
        holding: Holding<T>,
    ) -> Result<Self, GuidanceError> {
        // Check the circle once here rather than at the first hold.
        circle(&Vector2::zeros(), &holding)?;
        Ok(Self {
            sequencer: Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane)?,
            law,
            limiter: CourseRateLimiter::new(max_course_rate)?,
            holding,
            loiter: None,
            active: None,
        })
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
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    /// use orientate_examples::patrol::scenario;
    ///
    /// assert!(!scenario(LineOfSight::new(30.0_f64)?)?.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn is_complete(&self) -> bool {
        self.sequencer.is_complete()
    }
}

/// The loiter about a center.
fn circle<T: RealField + Copy>(center: &Vector2<T>, holding: &Holding<T>) -> Result<Loiter<T>, GuidanceError> {
    Loiter::new(
        Orbit::new(*center, holding.radius, holding.turn)?,
        LoiterLimit::Turns(holding.turns),
    )
}

impl<T, G> Guidance for PatrolGuidance<T, G>
where
    T: RealField + Copy,
    G: Guidance<Scalar = T, State = PathState<T>, Setpoint = CourseSetpoint<T>> + Copy,
{
    type Scalar = T;
    type State = VehicleState<T, 2>;
    type Setpoint = PatrolSetpoint<T>;

    // --8<-- [start:update]
    fn update(&mut self, vehicle: &VehicleState<T, 2>, time_step: T) -> Result<PatrolSetpoint<T>, GuidanceError> {
        // Work on a copy, so an error part-way leaves the guidance as it was.
        let mut next = *self;
        let progress = next.sequencer.update(&vehicle.position, time_step)?;
        let (active, state) = match progress {
            Progress::Moving { index, start, waypoint } => {
                let leg = Line::new(start, *waypoint.configuration())?;
                (Active::Leg(index), PathState::new(vehicle, &leg)?)
            }
            Progress::Holding { index, waypoint, .. } => {
                let mut loiter = match next.loiter {
                    Some(loiter) if next.active == Some(Active::Hold(index)) => loiter,
                    _ => circle(waypoint.configuration(), &next.holding)?,
                };
                let LoiterProgress { complete, .. } = loiter.update(&vehicle.position, time_step)?;
                if complete {
                    // The next update moves on to the next leg.
                    next.sequencer.end_hold();
                }
                next.loiter = Some(loiter);
                (Active::Hold(index), PathState::new(vehicle, loiter.orbit())?)
            }
            Progress::Complete { .. } | Progress::Aborted { .. } => {
                let loiter = circle(progress.target(), &next.holding)?;
                (Active::Finished, PathState::new(vehicle, loiter.orbit())?)
            }
        };
        if next.active != Some(active) {
            next.law.reset();
            next.active = Some(active);
        }
        let raw = next.law.update(&state, time_step)?;
        let course = next.limiter.update(&raw, time_step)?;
        *self = next;
        Ok(PatrolSetpoint {
            course,
            cross_track_error: state.cross_track_error(),
            progress,
        })
    }
    // --8<-- [end:update]

    fn reset(&mut self) {
        self.sequencer.reset();
        self.law.reset();
        self.limiter.reset();
        self.loiter = None;
        self.active = None;
    }
}

// --8<-- [start:scenario]
/// The guidance of the patrol scenario: a 500 m by 300 m circuit with a loiter at its second corner.
///
/// # Arguments
///
/// * `law` - The path-following law to fly it with.
///
/// # Returns
///
/// The guidance, before its first update.
///
/// # Errors
///
/// None in practice: the scenario's constants are valid.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::PurePursuit;
/// use orientate_examples::patrol::scenario;
///
/// assert!(!scenario(PurePursuit::new(40.0_f64)?)?.is_complete());
/// # Ok::<(), GuidanceError>(())
/// ```
pub fn scenario<T, G>(law: G) -> Result<PatrolGuidance<T, G>, GuidanceError>
where
    T: RealField + Copy,
    G: Guidance<Scalar = T>,
{
    // The first corner is held for two turns, or 200 s if the turns take longer.
    let corners = [
        (500.0, 0.0, 0.0),
        (500.0, 300.0, 200.0),
        (0.0, 300.0, 0.0),
        (0.0, 0.0, 0.0),
    ];
    let mut mission = Mission::new();
    for (first, second, hold_time) in corners {
        let corner = Vector2::new(convert(first), convert(second));
        let waypoint = Waypoint::builder(corner, convert(ACCEPTANCE_RADIUS)).hold_time(convert(hold_time));
        mission.push(waypoint.build()?)?;
    }
    let holding = Holding {
        radius: convert(60.0),
        turn: Turn::Positive,
        turns: convert(2.0),
    };
    PatrolGuidance::new(mission, law, convert(0.5), holding)
}
// --8<-- [end:scenario]

/// One step of a patrol: the vehicle before the step, and what the guidance commanded.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::LineOfSight;
/// use orientate_examples::patrol::{AutopilotHold, Patrol};
///
/// let sample = Patrol::new(LineOfSight::new(30.0_f32)?, AutopilotHold::Heading)?.step()?;
/// assert_eq!((sample.position.x, sample.heading), (0.0, 0.0));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatrolSample<T: RealField + Copy> {
    /// The time $t$, in seconds.
    pub time: T,
    /// The vehicle's position $p$.
    pub position: Vector2<T>,
    /// The vehicle's heading $\psi$, in radians.
    pub heading: T,
    /// What the guidance commanded.
    pub setpoint: PatrolSetpoint<T>,
}

/// What the vehicle's autopilot holds: the angle it measures and steers to the commanded course.
///
/// In wind the two differ by the crab angle, which decides what each path law can do.
///
/// # Examples
///
/// ```
/// use orientate_examples::patrol::AutopilotHold;
///
/// assert_ne!(AutopilotHold::Heading, AutopilotHold::GroundCourse);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutopilotHold {
    /// The heading $\psi$, from a compass.
    ///
    /// The wind then pushes the vehicle off the course commanded.
    Heading,
    /// The course over the ground $\chi$, from satellite navigation.
    ///
    /// The vehicle then crabs into the wind by itself.
    GroundCourse,
}

/// The patrol scenario in closed loop: guidance, heading autopilot, vehicle and gusting wind.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::IntegralLineOfSight;
/// use orientate_examples::patrol::{AutopilotHold, Patrol};
///
/// let mut patrol = Patrol::new(IntegralLineOfSight::new(30.0_f64, 2.0)?, AutopilotHold::Heading)?;
/// for _ in 0..100 {
///     patrol.step()?;
/// }
/// // Two seconds at 10 m/s, with a 1 m/s tailwind.
/// assert!((patrol.step()?.position.x - 22.0).abs() < 0.5);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Patrol<T: RealField + Copy, G> {
    guidance: PatrolGuidance<T, G>,
    autopilot: HeadingAutopilot<T>,
    hold: AutopilotHold,
    vehicle: Unicycle<T>,
    wind: GustingDrift<T>,
    step: u32,
}

impl<T, G> Patrol<T, G>
where
    T: RealField + Copy,
    G: Guidance<Scalar = T, State = PathState<T>, Setpoint = CourseSetpoint<T>> + Copy,
{
    /// Puts the vehicle at the origin, heading along the first leg.
    ///
    /// # Arguments
    ///
    /// * `law` - The path-following law to fly with.
    /// * `hold` - What the autopilot steers to the commanded course.
    ///
    /// # Returns
    ///
    /// The simulation at time zero.
    ///
    /// # Errors
    ///
    /// As [`scenario`].
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    /// use orientate_examples::patrol::{AutopilotHold, Patrol};
    ///
    /// assert!(!Patrol::new(LineOfSight::new(30.0_f64)?, AutopilotHold::Heading)?.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(law: G, hold: AutopilotHold) -> Result<Self, GuidanceError> {
        let vector = |(first, second): (f64, f64)| Vector2::new(convert(first), convert(second));
        Ok(Self {
            guidance: scenario(law)?,
            autopilot: HeadingAutopilot::new(convert(4.0))?,
            hold,
            vehicle: Unicycle::new(Vector2::zeros(), T::zero(), convert(SPEED), convert(1.0))?,
            wind: GustingDrift::new(vector(MEAN_WIND), vector(GUST), convert(GUST_PERIOD))?,
            step: 0,
        })
    }

    /// Whether the mission is complete.
    ///
    /// # Returns
    ///
    /// `true` once every waypoint has been reached and held.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    /// use orientate_examples::patrol::{AutopilotHold, Patrol};
    ///
    /// let mut patrol = Patrol::new(LineOfSight::new(30.0_f64)?, AutopilotHold::Heading)?;
    /// while !patrol.is_complete() {
    ///     patrol.step()?;
    /// }
    /// # assert!(patrol.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn is_complete(&self) -> bool {
        self.guidance.is_complete()
    }

    /// Runs the guidance once and moves the vehicle one [`TIME_STEP`].
    ///
    /// # Returns
    ///
    /// The vehicle before the step, and what the guidance commanded.
    ///
    /// # Errors
    ///
    /// Any error from the guidance or the vehicle, neither of which has then moved.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    /// use orientate_examples::patrol::{AutopilotHold, Patrol};
    ///
    /// let mut patrol = Patrol::new(LineOfSight::new(30.0_f64)?, AutopilotHold::Heading)?;
    /// patrol.step()?;
    /// assert!(patrol.step()?.position.x > 0.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step(&mut self) -> Result<PatrolSample<T>, GuidanceError> {
        self.step_timed(|update| update())
    }

    /// As [`Patrol::step`], with the guidance update wrapped by the caller, to time it.
    ///
    /// # Arguments
    ///
    /// * `timed` - Called once with the guidance update, whose result it returns.
    ///
    /// # Returns
    ///
    /// The vehicle before the step, and what the guidance commanded.
    ///
    /// # Errors
    ///
    /// As [`Patrol::step`].
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::path::LineOfSight;
    /// use orientate_examples::patrol::{AutopilotHold, Patrol};
    ///
    /// let mut updates = 0;
    /// let mut patrol = Patrol::new(LineOfSight::new(30.0_f64)?, AutopilotHold::Heading)?;
    /// patrol.step_timed(|update| {
    ///     updates += 1;
    ///     update()
    /// })?;
    /// assert_eq!(updates, 1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn step_timed(
        &mut self,
        timed: impl FnOnce(
            &mut dyn FnMut() -> Result<PatrolSetpoint<T>, GuidanceError>,
        ) -> Result<PatrolSetpoint<T>, GuidanceError>,
    ) -> Result<PatrolSample<T>, GuidanceError> {
        let time_step = convert::<f64, T>(TIME_STEP);
        let time = convert::<f64, T>(f64::from(self.step) * TIME_STEP);
        let wind = self.wind.velocity(time)?;
        let state = self.vehicle.vehicle_state(&wind);
        // --8<-- [start:loop]
        let mut guidance = self.guidance;
        let setpoint = timed(&mut || guidance.update(&state, time_step))?;
        // The vehicle always moves over the ground here, so it always has a course.
        let measured = match self.hold {
            AutopilotHold::Heading => self.vehicle.heading(),
            AutopilotHold::GroundCourse => state.course().unwrap_or_else(|| self.vehicle.heading()),
        };
        let turn_rate = self.autopilot.turn_rate(&setpoint.course, measured)?;
        // --8<-- [end:loop]
        let sample = PatrolSample {
            time,
            position: *self.vehicle.position(),
            heading: self.vehicle.heading(),
            setpoint,
        };
        self.vehicle.step(turn_rate, &wind, time_step)?;
        self.guidance = guidance;
        self.step = self.step.saturating_add(1);
        Ok(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::{AutopilotHold, Patrol, TIME_STEP, scenario};
    use nalgebra::Vector2;
    use orientate::vehicle::VehicleState;
    use orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit};
    use orientate::{Guidance, GuidanceError, Progress};

    /// Flies the scenario to the end, and returns the time and the turns' worth of holding.
    fn fly(mut patrol: Patrol<f64, IntegralLineOfSight<f64>>) -> (f64, f64) {
        let (mut elapsed, mut held) = (0.0, 0.0);
        while !patrol.is_complete() {
            let sample = patrol.step().unwrap();
            elapsed = sample.time;
            if matches!(sample.setpoint.progress, Progress::Holding { .. }) {
                held += TIME_STEP;
            }
            assert!(elapsed < 600.0, "never completed: {sample:?}");
        }
        (elapsed, held)
    }

    #[test]
    fn completes_the_mission_and_holds_for_two_turns() {
        let (elapsed, held) =
            fly(Patrol::new(IntegralLineOfSight::new(30.0, 2.0).unwrap(), AutopilotHold::Heading).unwrap());
        // 1600 m of legs at 10 m/s and the hold: two 377 m turns, after flying out to the circle.
        assert!(held > 65.0 && held < 100.0, "held {held} s");
        assert!((elapsed - held - 160.0).abs() < 30.0, "took {elapsed} s");
    }

    #[test]
    fn single_precision_flies_the_same_mission() {
        let mut double = Patrol::new(IntegralLineOfSight::new(30.0_f64, 2.0).unwrap(), AutopilotHold::Heading).unwrap();
        let mut single = Patrol::new(IntegralLineOfSight::new(30.0_f32, 2.0).unwrap(), AutopilotHold::Heading).unwrap();
        for _ in 0..5000 {
            let (double, single) = (double.step().unwrap(), single.step().unwrap());
            let gap = (single.position.cast::<f64>() - double.position).norm();
            assert!(gap < 0.5, "{gap} m apart at {} s", double.time);
        }
    }

    /// Pure pursuit commands a turn about the current ground course. An autopilot that holds the
    /// heading takes the crab angle for an error, and never stops turning.
    #[test]
    fn pure_pursuit_needs_an_autopilot_that_holds_the_ground_course() {
        let completes = |hold| {
            let mut patrol = Patrol::new(PurePursuit::new(30.0_f64).unwrap(), hold).unwrap();
            (0..20_000).any(|_| {
                patrol.step().unwrap();
                patrol.is_complete()
            })
        };
        assert!(completes(AutopilotHold::GroundCourse));
        assert!(!completes(AutopilotHold::Heading));
    }

    #[test]
    fn the_course_rate_stays_within_its_limit() {
        let mut patrol = Patrol::new(LineOfSight::new(30.0_f64).unwrap(), AutopilotHold::Heading).unwrap();
        while !patrol.is_complete() {
            assert!(patrol.step().unwrap().setpoint.course.course_rate.abs() <= 0.5);
        }
    }

    #[test]
    fn a_failed_update_changes_nothing() {
        let mut guidance = scenario(LineOfSight::new(30.0).unwrap()).unwrap();
        let vehicle = VehicleState::new(Vector2::zeros(), Vector2::new(10.0, 0.0));
        guidance.update(&vehicle, TIME_STEP).unwrap();
        let before = format!("{guidance:?}");
        let lost = VehicleState::new(Vector2::zeros(), Vector2::new(f64::NAN, 0.0));
        assert_eq!(guidance.update(&lost, TIME_STEP).err(), Some(GuidanceError::NonFinite));
        assert_eq!(format!("{guidance:?}"), before);
    }
}
