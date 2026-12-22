//! What every worked example shares: command-line options, closed-loop runs and the final check.
//!
//! - [`Options`]: the `--figure` flag that redraws an example's figures
//! - [`track`] and [`track_attitude`]: play a configuration-space law to a PD tracker with
//!   feedforward on a double integrator, in $\mathbb{R}^N$ or on $SO(3)$
//! - [`follow`]: steer a unicycle along a path with a path-following law
//! - [`require`]: fail the example if what its page claims is not so
//!
//! Each run returns one sample per step, which the example measures and plots.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{GuidanceError, LinearSegment, Sampler};
//! use orientate_examples::harness::track;
//! use orientate_examples::plant::DoubleIntegrator;
//!
//! let goal = Vector2::new(1.0, -0.5);
//! let mut law = Sampler::new(LinearSegment::minimum_jerk(Vector2::zeros(), goal, 2.0)?);
//! let mut plant = DoubleIntegrator::new(Vector2::zeros())?;
//! let samples = track(&mut law, &mut plant, 0.001, 3000)?;
//! assert_eq!(samples.len(), 3000);
//! assert!((plant.position() - goal).norm() < 1e-4);
//! # Ok::<(), GuidanceError>(())
//! ```

use estimate::manifold::Manifold;
use estimate::manifold::so3::{Right, So3};
use nalgebra::{SVector, Vector2, Vector3};
use orientate::vehicle::path::{CourseSetpoint, Path, PathState};
use orientate::{Guidance, GuidanceError, Setpoint};

use crate::plant::{AttitudeDoubleIntegrator, DoubleIntegrator};
use crate::vehicle::{Drift, HeadingAutopilot, Unicycle};

/// The PD tracker's position gain $k_p$, in $1/\text{s}^2$.
const POSITION_GAIN: f64 = 25.0;
/// The PD tracker's velocity gain $k_d$, in $1/\text{s}$: critically damped with [`POSITION_GAIN`].
const VELOCITY_GAIN: f64 = 10.0;
/// The heading autopilot's gain in [`follow`], in $1/\text{s}$.
const HEADING_GAIN: f64 = 10.0;

/// An example's command-line options.
///
/// # Examples
///
/// ```
/// use orientate_examples::harness::Options;
///
/// let options = Options::parse_from(["--figure"])?;
/// assert!(options.figure);
/// # Ok::<(), String>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Whether to redraw the example's figures in `docs/examples/figures/` (`--figure`).
    ///
    /// Off by default, so a plain run doesn't rewrite the committed figures.
    pub figure: bool,
}

impl Options {
    /// Reads the options from the process arguments.
    ///
    /// # Returns
    ///
    /// The options to run with.
    ///
    /// # Errors
    ///
    /// A message naming the argument, if one is unknown.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use orientate_examples::harness::Options;
    ///
    /// let options = Options::from_env()?;
    /// assert!(!options.figure);
    /// # Ok::<(), String>(())
    /// ```
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(std::env::args().skip(1))
    }

    /// Parses the options from a list of arguments.
    ///
    /// # Arguments
    ///
    /// * `arguments` - The arguments, without the program name.
    ///
    /// # Returns
    ///
    /// The parsed options.
    ///
    /// # Errors
    ///
    /// A message naming the argument, if one is unknown.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_examples::harness::Options;
    ///
    /// assert_eq!(Options::parse_from([""; 0]), Ok(Options { figure: false }));
    /// assert!(Options::parse_from(["--figures"]).is_err());
    /// ```
    pub fn parse_from<S: AsRef<str>>(arguments: impl IntoIterator<Item = S>) -> Result<Self, String> {
        let mut options = Self::default();
        for argument in arguments {
            match argument.as_ref() {
                "--figure" => options.figure = true,
                unknown => return Err(format!("unknown option {unknown} (expected --figure)")),
            }
        }
        Ok(options)
    }
}

/// Fails an example whose claim does not hold.
///
/// CI runs every example, so a page's claims are checked on every pull request.
///
/// # Arguments
///
/// * `holds` - Whether the claim holds.
/// * `claim` - The claim, as the error message.
///
/// # Returns
///
/// `Ok(())` if it holds.
///
/// # Errors
///
/// The claim, if it does not hold.
///
/// # Examples
///
/// ```
/// use orientate_examples::harness::require;
///
/// assert!(require(0.01 < 0.05, "the error stays under 0.05 m").is_ok());
/// assert_eq!(
///     require(false, "the error stays under 0.05 m"),
///     Err("does not hold: the error stays under 0.05 m".to_owned())
/// );
/// ```
pub fn require(holds: bool, claim: &str) -> Result<(), String> {
    if holds {
        Ok(())
    } else {
        Err(format!("does not hold: {claim}"))
    }
}

/// The acceleration a PD tracker with feedforward commands.
///
/// ```math
/// u = \ddot{q}_d + k_p (q_d - q) + k_d (\dot{q}_d - \dot{q}), \qquad k_p = 25, \quad k_d = 10
/// ```
///
/// # Arguments
///
/// * `setpoint` - The setpoint $q_d$, $\dot{q}_d$, $\ddot{q}_d$.
/// * `position` - The plant's configuration $q$.
/// * `velocity` - The plant's velocity $\dot{q}$.
///
/// # Returns
///
/// The commanded acceleration $u$.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::Setpoint;
/// use orientate_examples::harness::tracking_command;
///
/// let setpoint = Setpoint::hold(Vector1::new(1.0));
/// assert_eq!(tracking_command(&setpoint, &Vector1::new(0.0), &Vector1::new(0.0)).x, 25.0);
/// ```
pub fn tracking_command<const N: usize>(
    setpoint: &Setpoint<SVector<f64, N>>,
    position: &SVector<f64, N>,
    velocity: &SVector<f64, N>,
) -> SVector<f64, N> {
    setpoint.acceleration
        + (setpoint.position - position) * POSITION_GAIN
        + (setpoint.velocity - velocity) * VELOCITY_GAIN
}

/// One step of a run in configuration space: the setpoint, and the plant before it acts on it.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::Setpoint;
/// use orientate_examples::harness::TrackingSample;
///
/// let origin = Vector1::new(0.0);
/// let sample = TrackingSample { time: 0.0, setpoint: Setpoint::hold(origin), position: origin, velocity: origin };
/// assert_eq!(sample.setpoint.position, sample.position);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackingSample<const N: usize> {
    /// The time $t$, in seconds.
    pub time: f64,
    /// The setpoint the law returned.
    pub setpoint: Setpoint<SVector<f64, N>>,
    /// The plant's configuration $q$.
    pub position: SVector<f64, N>,
    /// The plant's velocity $\dot{q}$.
    pub velocity: SVector<f64, N>,
}

/// Plays an open-loop law to a PD tracker on a double integrator.
///
/// # Arguments
///
/// * `law` - The law, usually a [`Sampler`](orientate::Sampler).
/// * `plant` - The plant, left where the run ends.
/// * `time_step` - The time step $\Delta t$, in seconds.
/// * `steps` - The number of steps.
///
/// # Returns
///
/// One sample per step.
///
/// # Errors
///
/// Any error from the law or the plant, and [`GuidanceError::NonFinite`] if a setpoint is not
/// finite.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{GuidanceError, LinearSegment, Sampler};
/// use orientate_examples::harness::track;
/// use orientate_examples::plant::DoubleIntegrator;
///
/// let mut law = Sampler::new(LinearSegment::minimum_jerk(Vector1::new(0.0), Vector1::new(1.0), 1.0)?);
/// let mut plant = DoubleIntegrator::new(Vector1::new(0.0))?;
/// let samples = track(&mut law, &mut plant, 0.01, 200)?;
/// assert!(samples.iter().all(|sample| (sample.setpoint.position - sample.position).norm() < 0.01));
/// # Ok::<(), GuidanceError>(())
/// ```
pub fn track<G, const N: usize>(
    law: &mut G,
    plant: &mut DoubleIntegrator<f64, N>,
    time_step: f64,
    steps: u32,
) -> Result<Vec<TrackingSample<N>>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = (), Setpoint = Setpoint<SVector<f64, N>>>,
{
    let mut samples = Vec::new();
    for step in 0..steps {
        let setpoint = law.update(&(), time_step)?;
        if !setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        samples.push(TrackingSample {
            time: f64::from(step) * time_step,
            setpoint,
            position: *plant.position(),
            velocity: *plant.velocity(),
        });
        let acceleration = tracking_command(&setpoint, plant.position(), plant.velocity());
        plant.step(&acceleration, time_step)?;
    }
    Ok(samples)
}

/// One step of a run on $SO(3)$: the setpoint, and the body before it acts on it.
///
/// # Examples
///
/// ```
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::Vector3;
/// use orientate::Setpoint;
/// use orientate_examples::harness::AttitudeSample;
///
/// let level: So3<f64, Right> = So3::identity();
/// let sample = AttitudeSample {
///     time: 0.0,
///     setpoint: Setpoint::hold(level),
///     orientation: level,
///     angular_velocity: Vector3::zeros(),
/// };
/// assert_eq!(sample.error_angle(), 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttitudeSample {
    /// The time $t$, in seconds.
    pub time: f64,
    /// The setpoint the law returned.
    pub setpoint: Setpoint<So3<f64, Right>>,
    /// The body's orientation $q$.
    pub orientation: So3<f64, Right>,
    /// The body's angular velocity $\omega$, in the body frame.
    pub angular_velocity: Vector3<f64>,
}

impl AttitudeSample {
    /// The angle between the setpoint and the body, $\lVert q_d \boxminus q \rVert$.
    ///
    /// # Returns
    ///
    /// The error angle, in radians, in $[0, \pi]$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so3::{Right, So3};
    /// use nalgebra::Vector3;
    /// use orientate::Setpoint;
    /// use orientate_examples::harness::AttitudeSample;
    ///
    /// let sample = AttitudeSample {
    ///     time: 0.0,
    ///     setpoint: Setpoint::hold(So3::from_axis_radians(&Vector3::z_axis(), 0.5)),
    ///     orientation: So3::identity(),
    ///     angular_velocity: Vector3::zeros(),
    /// };
    /// assert!((sample.error_angle() - 0.5).abs() < 1e-12);
    /// ```
    pub fn error_angle(&self) -> f64 {
        self.setpoint.position.boxminus(&self.orientation).norm()
    }
}

/// The angular acceleration an attitude PD tracker with feedforward commands.
///
/// With $q_e = q^{-1} \otimes q_d$ the rotation from the body to the reference, it carries the
/// reference rates into the body frame and commands
///
/// ```math
/// u = q_e \, \dot{\omega}_d + k_p (q_d \boxminus q) + k_d \left( q_e \, \omega_d - \omega \right)
/// ```
///
/// # Arguments
///
/// * `setpoint` - The setpoint $q_d$, $\omega_d$, $\dot{\omega}_d$.
/// * `orientation` - The body's orientation $q$.
/// * `angular_velocity` - The body's angular velocity $\omega$, in the body frame.
///
/// # Returns
///
/// The commanded angular acceleration $u$, in the body frame.
///
/// # Examples
///
/// ```
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::Vector3;
/// use orientate::Setpoint;
/// use orientate_examples::harness::attitude_command;
///
/// let level: So3<f64, Right> = So3::identity();
/// let command = attitude_command(&Setpoint::hold(level), &level, &Vector3::new(0.1, 0.0, 0.0));
/// assert_eq!(command, Vector3::new(-1.0, 0.0, 0.0));
/// ```
pub fn attitude_command(
    setpoint: &Setpoint<So3<f64, Right>>,
    orientation: &So3<f64, Right>,
    angular_velocity: &Vector3<f64>,
) -> Vector3<f64> {
    let error_rotation = orientation.unit_quaternion().inverse() * setpoint.position.unit_quaternion();
    let angle_error = setpoint.position.boxminus(orientation);
    let rate_error = error_rotation * setpoint.velocity - angular_velocity;
    error_rotation * setpoint.acceleration + angle_error * POSITION_GAIN + rate_error * VELOCITY_GAIN
}

/// Plays an open-loop law to an attitude PD tracker on a rotational double integrator.
///
/// # Arguments
///
/// * `law` - The law, usually a [`Sampler`](orientate::Sampler).
/// * `plant` - The body, left where the run ends.
/// * `time_step` - The time step $\Delta t$, in seconds.
/// * `steps` - The number of steps.
///
/// # Returns
///
/// One sample per step.
///
/// # Errors
///
/// Any error from the law or the plant, and [`GuidanceError::NonFinite`] if a setpoint is not
/// finite.
///
/// # Examples
///
/// ```
/// use estimate::manifold::so3::{Right, So3};
/// use nalgebra::Vector3;
/// use orientate::{GuidanceError, LinearSegment, Sampler};
/// use orientate_examples::harness::track_attitude;
/// use orientate_examples::plant::AttitudeDoubleIntegrator;
///
/// let level: So3<f64, Right> = So3::identity();
/// let yawed: So3<f64, Right> = So3::from_axis_radians(&Vector3::z_axis(), 1.0);
/// let mut law = Sampler::new(LinearSegment::minimum_jerk(level, yawed, 1.0)?);
/// let mut plant = AttitudeDoubleIntegrator::new(level)?;
/// let samples = track_attitude(&mut law, &mut plant, 0.001, 2000)?;
/// assert!(samples.iter().all(|sample| sample.error_angle() < 1e-3));
/// # Ok::<(), GuidanceError>(())
/// ```
pub fn track_attitude<G>(
    law: &mut G,
    plant: &mut AttitudeDoubleIntegrator<f64>,
    time_step: f64,
    steps: u32,
) -> Result<Vec<AttitudeSample>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = (), Setpoint = Setpoint<So3<f64, Right>>>,
{
    let mut samples = Vec::new();
    for step in 0..steps {
        let setpoint = law.update(&(), time_step)?;
        if !setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        samples.push(AttitudeSample {
            time: f64::from(step) * time_step,
            setpoint,
            orientation: *plant.orientation(),
            angular_velocity: *plant.angular_velocity(),
        });
        let command = attitude_command(&setpoint, plant.orientation(), plant.angular_velocity());
        plant.step(&command, time_step)?;
    }
    Ok(samples)
}

/// One step of a path-following run: the vehicle before the step, and what the law commanded.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::path::CourseSetpoint;
/// use orientate_examples::harness::FollowingSample;
///
/// let sample = FollowingSample {
///     time: 0.0,
///     position: Vector2::new(0.0, 3.0),
///     heading: 0.0,
///     cross_track_error: 3.0,
///     setpoint: CourseSetpoint::new(-0.5, 0.0),
/// };
/// assert_eq!(sample.position.y, sample.cross_track_error);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowingSample {
    /// The time $t$, in seconds.
    pub time: f64,
    /// The vehicle's position $p$.
    pub position: Vector2<f64>,
    /// The vehicle's heading $\psi$, in radians.
    pub heading: f64,
    /// The signed cross-track error $e$.
    pub cross_track_error: f64,
    /// The course setpoint the law returned.
    pub setpoint: CourseSetpoint<f64>,
}

/// Steers a unicycle along a path with a path-following law and a heading autopilot.
///
/// The autopilot steers the heading, not the course over the ground, so a drift across the path
/// makes the vehicle crab.
///
/// # Arguments
///
/// * `law` - The path-following law.
/// * `path` - The path to follow.
/// * `drift` - The wind or current, from time zero.
/// * `vehicle` - The vehicle, left where the run ends.
/// * `time_step` - The time step $\Delta t$, in seconds.
/// * `steps` - The number of steps.
///
/// # Returns
///
/// One sample per step.
///
/// # Errors
///
/// Any error from the path, the law, the drift or the vehicle.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::path::{Line, LineOfSight};
/// use orientate_examples::harness::follow;
/// use orientate_examples::vehicle::{ConstantDrift, Unicycle};
///
/// let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?;
/// let calm = ConstantDrift::new(Vector2::zeros())?;
/// let mut vehicle = Unicycle::new(Vector2::new(0.0, 30.0), 0.0, 5.0, 1.0)?;
/// let samples = follow(&mut LineOfSight::new(20.0)?, &line, &calm, &mut vehicle, 0.01, 6000)?;
/// assert!(samples.last().is_some_and(|sample| sample.cross_track_error.abs() < 1e-3));
/// # Ok::<(), GuidanceError>(())
/// ```
pub fn follow<G, P, D>(
    law: &mut G,
    path: &P,
    drift: &D,
    vehicle: &mut Unicycle<f64>,
    time_step: f64,
    steps: u32,
) -> Result<Vec<FollowingSample>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>>,
    P: Path<Scalar = f64>,
    D: Drift<Scalar = f64>,
{
    let autopilot = HeadingAutopilot::new(HEADING_GAIN)?;
    let mut samples = Vec::new();
    for step in 0..steps {
        let time = f64::from(step) * time_step;
        let drift_velocity = drift.velocity(time)?;
        let state = PathState::new(&vehicle.vehicle_state(&drift_velocity), path)?;
        let setpoint = law.update(&state, time_step)?;
        samples.push(FollowingSample {
            time,
            position: *vehicle.position(),
            heading: vehicle.heading(),
            cross_track_error: state.cross_track_error(),
            setpoint,
        });
        let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading())?;
        vehicle.step(turn_rate, &drift_velocity, time_step)?;
    }
    Ok(samples)
}
