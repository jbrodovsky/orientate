//! Line-of-sight with and without integral action, in a cross current.

use nalgebra::Vector2;
use orientate::vehicle::path::{CourseSetpoint, PathState};
use orientate::vehicle::path::{IntegralLineOfSight, Line, LineOfSight};
use orientate::{Guidance, GuidanceError};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::{TIME_STEP, times};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

/// A current across the path, in m/s.
const CURRENT: Vector2<f64> = Vector2::new(0.0, 3.0);
/// The run length, in seconds.
const DURATION: f64 = 60.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:law]
    let lookahead = 20.0;
    let integral_gain = 1.0;
    let mut integral = IntegralLineOfSight::new(lookahead, integral_gain)?;
    let mut proportional = LineOfSight::new(lookahead)?;
    // --8<-- [end:law]

    let plain = drifting_run(&mut proportional)?;
    let corrected = drifting_run(&mut integral)?;
    for (name, run) in [("LOS", &plain), ("ILOS", &corrected)] {
        let last = run.last().map_or(f64::NAN, |point| point.1);
        println!("{name}: cross-track error after {DURATION} s: {last:.3} m");
    }
    if figure::requested() {
        Figure::new("time (s)", "cross-track error (m)")
            .line("LOS", Color::Orange, plain)
            .line("ILOS", Color::Blue, corrected)
            .save("ilos_error")?;
    }
    Ok(())
}

/// Follows the first axis in the current, steering heading, and records the error.
///
/// The autopilot holds the commanded angle as a heading, so the current pushes the vehicle
/// sideways: the case integral line-of-sight is for.
fn drifting_run<L>(law: &mut L) -> Result<Vec<(f64, f64)>, GuidanceError>
where
    L: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>>,
{
    let line = Line::new(Vector2::zeros(), Vector2::new(100.0, 0.0))?;
    let mut vehicle = Unicycle::new(Vector2::new(0.0, 30.0), 0.0, 10.0, 1.0)?;
    let autopilot = HeadingAutopilot::new(2.0)?;
    let mut errors = Vec::new();
    for time in times(DURATION, TIME_STEP) {
        let state = PathState::new(&vehicle.vehicle_state(&CURRENT), &line)?;
        let setpoint = law.update(&state, TIME_STEP)?;
        errors.push((time, state.cross_track_error()));
        vehicle.step(autopilot.turn_rate(&setpoint, vehicle.heading())?, &CURRENT, TIME_STEP)?;
    }
    Ok(errors)
}
