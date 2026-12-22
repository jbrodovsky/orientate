//! Walking a mission waypoint by waypoint, under both switching rules.
//!
//! A vehicle flies four waypoints by line-of-sight guidance in a steady current, which holds it
//! further off each leg than the acceptance radius. With the radius alone the first waypoint is
//! never reached and the vehicle flies on; with the leg plane as well, passing a waypoint counts.
//!
//! Run it with `cargo run -p orientate-examples --example sequencing`. Add `-- --figure` to redraw
//! `docs/examples/figures/sequencing.svg`. It fails if the leg-plane mission does not complete, or
//! the radius-only one does.

use std::error::Error;

use nalgebra::Vector2;
use orientate::vehicle::path::{Line, LineOfSight, PathState};
use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
use orientate_examples::figure::{Color, Corner, Figure};
use orientate_examples::harness::{Options, require};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.02;
/// The steps flown at most: 160 s.
const STEPS: u32 = 8000;
/// The acceptance radius of every waypoint, in meters.
const ACCEPTANCE_RADIUS: f64 = 4.0;

/// The waypoints of the mission, in meters.
const fn corners() -> [Vector2<f64>; 4] {
    [
        Vector2::new(150.0, 0.0),
        Vector2::new(150.0, 100.0),
        Vector2::new(0.0, 100.0),
        Vector2::new(0.0, 0.0),
    ]
}

/// What one flight did.
struct Flight {
    /// The vehicle's position at every step.
    track: Vec<(f64, f64)>,
    /// When each waypoint was reached, in seconds.
    reached: Vec<f64>,
    /// Whether the mission completed.
    complete: bool,
}

/// Flies the mission under one switching rule.
fn fly(switching_rule: SwitchingRule) -> Result<Flight, GuidanceError> {
    // --8<-- [start:mission]
    let mut mission = Mission::<Vector2<f64>, 8>::new();
    for corner in corners() {
        mission.push(Waypoint::new(corner, ACCEPTANCE_RADIUS)?)?;
    }
    let mut sequencer = Sequencer::new(mission, switching_rule)?;
    // --8<-- [end:mission]

    let current = Vector2::new(0.7, 0.7);
    let mut vehicle = Unicycle::new(Vector2::new(0.0, 0.0), 0.0, 5.0, 1.0)?;
    let mut law = LineOfSight::new(40.0)?;
    let autopilot = HeadingAutopilot::new(4.0)?;
    let mut flight = Flight {
        track: Vec::new(),
        reached: Vec::new(),
        complete: false,
    };
    let mut active = 0;
    for step in 0..STEPS {
        flight.track.push((vehicle.position().x, vehicle.position().y));
        // --8<-- [start:step]
        // The sequencer says which leg is active; a path law follows it.
        let progress = sequencer.update(vehicle.position(), TIME_STEP)?;
        let (index, leg) = match progress {
            Progress::Moving { index, start, waypoint } => (index, Line::new(start, *waypoint.configuration())?),
            Progress::Holding { .. } | Progress::Complete { .. } | Progress::Aborted { .. } => {
                flight.complete = sequencer.is_complete();
                flight.reached.push(f64::from(step) * TIME_STEP);
                break;
            }
        };
        let state = PathState::new(&vehicle.vehicle_state(&current), &leg)?;
        let setpoint = law.update(&state, TIME_STEP)?;
        // --8<-- [end:step]
        if index != active {
            active = index;
            flight.reached.push(f64::from(step) * TIME_STEP);
        }
        let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading())?;
        vehicle.step(turn_rate, &current, TIME_STEP)?;
    }
    Ok(flight)
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    let radius_only = fly(SwitchingRule::AcceptanceRadius)?;
    let leg_plane = fly(SwitchingRule::AcceptanceRadiusOrLegPlane)?;
    for (name, flight) in [("radius", &radius_only), ("radius or leg plane", &leg_plane)] {
        let times: Vec<String> = flight.reached.iter().map(|time| format!("{time:.1}")).collect();
        println!(
            "{name}: complete = {}, waypoints reached at [{}] s",
            flight.complete,
            times.join(", ")
        );
    }

    if options.figure {
        let mut plan = vec![(0.0, 0.0)];
        plan.extend(corners().map(|corner| (corner.x, corner.y)));
        // The radius-only flight never turns, so only its first stretch is drawn.
        let first_stretch = radius_only.track.iter().copied().take_while(|(east, _)| *east < 230.0);
        let path = Figure::new("first axis (m)", "second axis (m)")
            .equal_axes()
            .legend(Corner::MiddleRight)
            .dashed("legs", Color::Grey, plan)
            .line("radius only", Color::Orange, first_stretch)
            .line("radius or leg plane", Color::Blue, leg_plane.track.iter().copied())
            .dots("waypoint", Color::Black, corners().map(|corner| (corner.x, corner.y)))
            .save("sequencing")?;
        println!("wrote {}", path.display());
    }

    require(leg_plane.complete, "the mission completes with the leg plane")?;
    require(
        !radius_only.complete && radius_only.reached.is_empty(),
        "the radius alone never reaches the first waypoint",
    )?;
    Ok(())
}
