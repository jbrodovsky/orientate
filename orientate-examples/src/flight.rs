//! The closed loop the path-following examples share: path, law, autopilot, vehicle.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate::vehicle::path::{Line, LineOfSight};
//! use orientate_examples::flight::{Scenario, follow_path};
//!
//! let line = Line::new(Vector2::zeros(), Vector2::new(100.0, 0.0))?;
//! let flight = follow_path(&mut LineOfSight::new(20.0)?, &line, &Scenario::new(30.0))?;
//! assert!(flight.last().is_some_and(|sample| sample.cross_track_error.abs() < 0.5));
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::Vector2;
use orientate::vehicle::path::{CourseSetpoint, Path, PathState};
use orientate::{Guidance, GuidanceError};

use crate::vehicle::{HeadingAutopilot, Unicycle};

/// The time step of every path-following run, in seconds.
pub const TIME_STEP: f64 = 0.05;

/// Where a run starts and what disturbs it.
///
/// The vehicle starts heading along the first axis.
///
/// # Examples
///
/// ```
/// use orientate_examples::flight::Scenario;
///
/// let scenario = Scenario::new(10.0);
/// assert!((scenario.speed - 10.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scenario {
    /// The starting position, in metres.
    pub start: Vector2<f64>,
    /// The speed through the air or water, in m/s.
    pub speed: f64,
    /// The turn-rate limit, in rad/s.
    pub max_turn_rate: f64,
    /// A steady wind or current, in m/s.
    pub drift: Vector2<f64>,
    /// How long to run, in seconds.
    pub duration: f64,
}

impl Scenario {
    /// A 10 m/s vehicle starting 30 m to the side of the first axis, in still air.
    ///
    /// # Arguments
    ///
    /// * `duration` - How long to run, in seconds.
    ///
    /// # Returns
    ///
    /// The scenario; change its fields for another.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::flight::Scenario;
    ///
    /// assert!(Scenario::new(5.0).drift.norm() < 1e-12);
    /// ```
    pub fn new(duration: f64) -> Self {
        Self {
            start: Vector2::new(0.0, 30.0),
            speed: 10.0,
            max_turn_rate: 1.0,
            drift: Vector2::zeros(),
            duration,
        }
    }
}

/// One instant of a run.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::path::CourseSetpoint;
/// use orientate_examples::flight::Sample;
///
/// let sample = Sample {
///     time: 0.0,
///     position: Vector2::zeros(),
///     cross_track_error: 0.0,
///     setpoint: CourseSetpoint::new(0.0, 0.0),
/// };
/// assert!(sample.setpoint.is_finite());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Time since the start, in seconds.
    pub time: f64,
    /// The position, in metres.
    pub position: Vector2<f64>,
    /// The signed cross-track error, in metres.
    pub cross_track_error: f64,
    /// What the law commanded.
    pub setpoint: CourseSetpoint<f64>,
}

/// The instants of a run: multiples of `time_step` from zero, up to but not including `duration`.
///
/// # Arguments
///
/// * `duration` - How long the run lasts, in seconds.
/// * `time_step` - The control step, in seconds.
///
/// # Returns
///
/// The times, in seconds.
///
/// # Examples
///
/// ```
/// assert_eq!(orientate_examples::flight::times(1.0, 0.25).count(), 4);
/// ```
pub fn times(duration: f64, time_step: f64) -> impl Iterator<Item = f64> {
    (0..u32::MAX)
        .map(move |step| f64::from(step) * time_step)
        .take_while(move |time| *time < duration)
}

// --8<-- [start:loop]
/// Steers a unicycle along `path` with `law` and records every step.
///
/// # Arguments
///
/// * `law` - The path-following law.
/// * `path` - The path to follow.
/// * `scenario` - The start, the vehicle and the disturbance.
///
/// # Returns
///
/// One [`Sample`] per time step.
///
/// # Errors
///
/// Any [`GuidanceError`] from the law, the path or the vehicle.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::{Line, VectorField};
/// use orientate_examples::flight::{Scenario, follow_path};
///
/// let line = Line::new(Vector2::zeros(), Vector2::new(100.0, 0.0))?;
/// let flight = follow_path(&mut VectorField::new(1.2, 0.05)?, &line, &Scenario::new(1.0))?;
/// assert!(!flight.is_empty());
/// # Ok::<(), GuidanceError>(())
/// ```
pub fn follow_path<L, P>(law: &mut L, path: &P, scenario: &Scenario) -> Result<Vec<Sample>, GuidanceError>
where
    L: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>>,
    P: Path<Scalar = f64>,
{
    let mut vehicle = Unicycle::new(scenario.start, 0.0, scenario.speed, scenario.max_turn_rate)?;
    let autopilot = HeadingAutopilot::new(2.0)?;
    let mut samples = Vec::new();
    for time in times(scenario.duration, TIME_STEP) {
        let state = PathState::new(&vehicle.vehicle_state(&scenario.drift), path)?;
        let setpoint = law.update(&state, TIME_STEP)?;
        samples.push(Sample {
            time,
            position: *vehicle.position(),
            cross_track_error: state.cross_track_error(),
            setpoint,
        });
        // The autopilot steers heading; in a drift, correct by the measured course instead.
        let course = state.vehicle().course().unwrap_or_else(|| vehicle.heading());
        vehicle.step(autopilot.turn_rate(&setpoint, course)?, &scenario.drift, TIME_STEP)?;
    }
    Ok(samples)
}
// --8<-- [end:loop]

/// The ground track of a run, for a plan view.
///
/// # Arguments
///
/// * `samples` - The run.
///
/// # Returns
///
/// The `(x, y)` positions.
///
/// # Examples
///
/// ```
/// assert!(orientate_examples::flight::track(&[]).is_empty());
/// ```
pub fn track(samples: &[Sample]) -> Vec<(f64, f64)> {
    samples
        .iter()
        .map(|sample| (sample.position.x, sample.position.y))
        .collect()
}

/// The cross-track error of a run against time.
///
/// # Arguments
///
/// * `samples` - The run.
///
/// # Returns
///
/// The `(time, error)` points.
///
/// # Examples
///
/// ```
/// assert!(orientate_examples::flight::errors(&[]).is_empty());
/// ```
pub fn errors(samples: &[Sample]) -> Vec<(f64, f64)> {
    samples
        .iter()
        .map(|sample| (sample.time, sample.cross_track_error))
        .collect()
}
