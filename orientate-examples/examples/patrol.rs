//! One mission in gusting wind, flown by four path-following laws and two autopilots.
//!
//! A vehicle that can't stop flies a 500 m by 300 m circuit and circles the second corner twice.
//! `PatrolGuidance` sequences the legs and the loiter and limits the course rate; only the
//! path-following law and what the autopilot holds change from run to run. The firmware runs the
//! same guidance in `f32`.
//!
//! Run it with `cargo run -p orientate-examples --example patrol`. Add `-- --figure` to redraw
//! `docs/examples/figures/patrol.svg` and `patrol_error.svg`. It fails if a law that should
//! complete the mission does not, if pure pursuit does while the autopilot holds the heading, or if
//! the integral does not reduce the error of line-of-sight guidance.

use std::error::Error;

use orientate::vehicle::path::{CourseSetpoint, IntegralLineOfSight, LineOfSight, PathState, PurePursuit, VectorField};
use orientate::{Guidance, GuidanceError, Progress};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::metrics::CrossTrackMetrics;
use orientate_examples::patrol::{AutopilotHold, Patrol, PatrolSample};

/// The longest run, in steps: 600 s.
const MAX_STEPS: u32 = 30_000;
/// How long after a change of path to start scoring, in seconds.
const SETTLING_TIME: f64 = 15.0;

/// What one law flew.
struct Flight {
    /// The law's name.
    name: &'static str,
    /// What the autopilot held.
    hold: AutopilotHold,
    /// Every step.
    samples: Vec<PatrolSample<f64>>,
    /// The cross-track error on the legs, once settled.
    settled: CrossTrackMetrics<f64>,
    /// Whether the mission completed.
    complete: bool,
}

// --8<-- [start:fly]
/// Flies the mission with one law.
fn fly<G>(name: &'static str, law: G, hold: AutopilotHold) -> Result<Flight, GuidanceError>
where
    G: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>> + Copy,
{
    let mut patrol = Patrol::new(law, hold)?;
    let (mut samples, mut settled) = (Vec::new(), CrossTrackMetrics::new());
    let (mut last_leg, mut leg_started) = (None, 0.0);
    for _ in 0..MAX_STEPS {
        if patrol.is_complete() {
            break;
        }
        let sample = patrol.step()?;
        // Score the legs only, once the turn onto each has settled.
        let leg = match sample.setpoint.progress {
            Progress::Moving { index, .. } => Some(index),
            _ => None,
        };
        if leg != last_leg {
            (last_leg, leg_started) = (leg, sample.time);
        }
        if leg.is_some() && sample.time - leg_started >= SETTLING_TIME {
            settled.record(sample.setpoint.cross_track_error)?;
        }
        samples.push(sample);
    }
    Ok(Flight {
        name,
        hold,
        samples,
        settled,
        complete: patrol.is_complete(),
    })
}
// --8<-- [end:fly]

/// How long the flight took, in seconds.
fn time_flown(flight: &Flight) -> f64 {
    flight.samples.last().map_or(0.0, |sample| sample.time)
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:laws]
    let mut flights = Vec::new();
    for hold in [AutopilotHold::Heading, AutopilotHold::GroundCourse] {
        flights.push(fly("LOS", LineOfSight::new(30.0)?, hold)?);
        flights.push(fly("ILOS", IntegralLineOfSight::new(30.0, 2.0)?, hold)?);
        flights.push(fly("pure pursuit", PurePursuit::new(30.0)?, hold)?);
        flights.push(fly("vector field", VectorField::new(1.2, 0.04)?, hold)?);
    }
    // --8<-- [end:laws]
    println!(
        "{:<14}{:<14}{:>10}{:>16}{:>16}",
        "autopilot", "law", "time (s)", "RMS error (m)", "max error (m)"
    );
    for flight in &flights {
        let hold = match flight.hold {
            AutopilotHold::Heading => "heading",
            AutopilotHold::GroundCourse => "ground course",
        };
        if flight.complete {
            println!(
                "{hold:<14}{:<14}{:>10.1}{:>16.2}{:>16.2}",
                flight.name,
                time_flown(flight),
                flight.settled.rms_error().unwrap_or(f64::NAN),
                flight.settled.max_error().unwrap_or(f64::NAN)
            );
        } else {
            println!("{hold:<14}{:<14}  never completes", flight.name);
        }
    }

    if options.figure {
        draw(&flights)?;
    }

    for flight in &flights {
        let should_complete = flight.name != "pure pursuit" || flight.hold == AutopilotHold::GroundCourse;
        require(
            flight.complete == should_complete,
            "every law completes the mission, except pure pursuit on a heading autopilot",
        )?;
        let from_home = flight.samples.last().map_or(f64::NAN, |sample| sample.position.norm());
        require(
            !should_complete || from_home < 20.0,
            "the vehicle ends at the last waypoint",
        )?;
    }
    let error = |name: &str| {
        flights
            .iter()
            .find(|flight| flight.name == name && flight.hold == AutopilotHold::Heading)
            .and_then(|flight| flight.settled.rms_error())
    };
    require(
        error("ILOS")
            .zip(error("LOS"))
            .is_some_and(|(integral, plain)| integral < plain / 2.0),
        "the integral at least halves the error of an autopilot that holds the heading",
    )?;
    Ok(())
}

/// Draws the plan view, and the cross-track error on the first leg.
fn draw(flights: &[Flight]) -> Result<(), Box<dyn Error>> {
    let corners = [(0.0, 0.0), (500.0, 0.0), (500.0, 300.0), (0.0, 300.0), (0.0, 0.0)];
    let mut plan = Figure::new("first axis (m)", "second axis (m)")
        .equal_axes()
        .legend(Corner::Center)
        .dashed("legs", Color::Grey, corners);
    let mut heading = Figure::new("time (s)", "error, holding heading (m)");
    let mut course = Figure::new("time (s)", "error, holding course (m)").legend(Corner::UpperRight);
    for flight in flights {
        let color = match flight.name {
            "LOS" => Color::Orange,
            "ILOS" => Color::Blue,
            "pure pursuit" => Color::Green,
            _ => Color::Purple,
        };
        // The first leg, whose error starts at zero.
        let first_leg = flight
            .samples
            .iter()
            .take_while(|sample| matches!(sample.setpoint.progress, Progress::Moving { index: 0, .. }))
            .map(|sample| (sample.time, sample.setpoint.cross_track_error));
        match (flight.hold, flight.complete) {
            (AutopilotHold::Heading, true) => {
                heading = heading.line("", color, first_leg);
                let track = flight
                    .samples
                    .iter()
                    .map(|sample| (sample.position.x, sample.position.y));
                plan = plan.line(flight.name, color, track);
            }
            (AutopilotHold::Heading, false) => {}
            (AutopilotHold::GroundCourse, _) => {
                course = course.line(flight.name, color, first_leg);
            }
        }
    }
    println!("wrote {}", plan.save("patrol")?.display());
    println!("wrote {}", save_panels("patrol_error", &[heading, course])?.display());
    Ok(())
}
