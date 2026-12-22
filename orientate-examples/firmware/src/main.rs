//! A waypoint mission on a Cortex-M4F: sequencer, line-of-sight and course-rate limiter, all in
//! `f32`, with no allocator. It flies a simulated vehicle and reports over semihosting.
//!
//! Built for `thumbv7em-none-eabihf` it is `no_std` and `no_main` and runs under
//! `qemu-system-arm -machine mps2-an386`. Built for the host it flies the same mission and prints
//! the same report.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

use core::fmt::{self, Write};

use nalgebra::{ComplexField, RealField, Vector2};
use orientate::vehicle::VehicleState;
use orientate::vehicle::path::{CourseRateLimiter, CourseSetpoint, Line, LineOfSight, PathState};
use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};

/// The control step, in seconds.
const TIME_STEP: f32 = 0.05;
/// The speed of the simulated vehicle, in m/s.
const SPEED: f32 = 12.0;
/// The most steps a run may take.
const STEP_LIMIT: u32 = 4000;
/// The waypoints, in metres.
const CORNERS: [(f32, f32); 4] = [(100.0, 0.0), (100.0, 80.0), (0.0, 80.0), (0.0, 0.0)];

/// Why the run stopped.
#[derive(Debug)]
enum Failure {
    /// A guidance call failed.
    Guidance(GuidanceError),
    /// Writing the report failed.
    Output,
    /// The mission did not finish within [`STEP_LIMIT`] steps.
    Unfinished,
}

impl From<GuidanceError> for Failure {
    fn from(error: GuidanceError) -> Self {
        Self::Guidance(error)
    }
}

impl From<fmt::Error> for Failure {
    fn from(_: fmt::Error) -> Self {
        Self::Output
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Guidance(error) => write!(formatter, "guidance: {error}"),
            Self::Output => formatter.write_str("could not write the report"),
            Self::Unfinished => formatter.write_str("the mission did not finish"),
        }
    }
}

/// The simulated vehicle: constant speed, heading set by a proportional autopilot.
struct Vehicle {
    /// The position, in metres.
    position: Vector2<f32>,
    /// The heading, in radians.
    heading: f32,
}

impl Vehicle {
    /// The position and velocity, as the guidance laws read them.
    fn state(&self) -> VehicleState<f32, 2> {
        let direction = Vector2::new(ComplexField::cos(self.heading), ComplexField::sin(self.heading));
        VehicleState::new(self.position, direction * SPEED)
    }

    /// Turns toward the setpoint and moves one step.
    fn step(&mut self, setpoint: CourseSetpoint<f32>) {
        let heading_error = orientate::vehicle::wrap_angle(setpoint.course - self.heading);
        let turn_rate = RealField::clamp(setpoint.course_rate + 2.0 * heading_error, -1.0, 1.0);
        self.position += self.state().velocity * TIME_STEP;
        self.heading += turn_rate * TIME_STEP;
    }
}

// --8<-- [start:flight]
/// Flies the mission, writing a line each time a leg starts.
fn fly(out: &mut impl Write) -> Result<(), Failure> {
    let mut mission = Mission::<Vector2<f32>, 8>::new();
    for (x, y) in CORNERS {
        mission.push(Waypoint::new(Vector2::new(x, y), 8.0)?)?;
    }
    let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane)?;
    let mut steering = LineOfSight::new(15.0)?;
    let mut limiter = CourseRateLimiter::new(0.8)?;
    let mut vehicle = Vehicle {
        position: Vector2::zeros(),
        heading: 0.0,
    };
    let mut leg_index = None;
    for step in 0..STEP_LIMIT {
        let Progress::Moving { index, start, waypoint } = sequencer.update(&vehicle.position, TIME_STEP)? else {
            writeln!(out, "mission complete after {step} steps")?;
            return Ok(());
        };
        let leg = Line::new(start, *waypoint.configuration())?;
        let state = PathState::new(&vehicle.state(), &leg)?;
        if leg_index != Some(index) {
            leg_index = Some(index);
            writeln!(
                out,
                "leg {index} at step {step}: cross-track error {:.2} m",
                state.cross_track_error()
            )?;
        }
        let raw = steering.update(&state, TIME_STEP)?;
        vehicle.step(limiter.update(&raw, TIME_STEP)?);
    }
    Err(Failure::Unfinished)
}
// --8<-- [end:flight]

/// The bare-metal entry point and output.
#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::{Failure, fly};

    #[entry]
    fn main() -> ! {
        let status = match run() {
            Ok(()) => debug::EXIT_SUCCESS,
            Err(failure) => {
                if let Ok(mut out) = hio::hstderr() {
                    let _ = writeln!(out, "error: {failure}");
                }
                debug::EXIT_FAILURE
            }
        };
        debug::exit(status);
        loop {
            cortex_m::asm::wfi();
        }
    }

    /// Flies the mission with the report going to the debugger.
    fn run() -> Result<(), Failure> {
        let mut out = hio::hstdout().map_err(|()| Failure::Output)?;
        fly(&mut out)
    }
}

/// The host build: the same mission, printed with std.
#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut report = String::new();
    let outcome = fly(&mut report);
    print!("{report}");
    outcome.map_err(|failure| failure.to_string().into())
}
