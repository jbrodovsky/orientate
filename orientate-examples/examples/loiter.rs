//! Loitering for a number of turns about a point the vehicle starts from.
//!
//! A `Loiter` counts and does not steer: a path law follows its orbit, and the loiter reports the
//! time and the turns. The vehicle starts at the center, as it does when a mission reaches a
//! loiter waypoint, and turns count only once it is at least half a radius out.
//!
//! Run it with `cargo run -p orientate-examples --example loiter`. Add `-- --figure` to redraw
//! `docs/examples/figures/loiter.svg` and `loiter_turns.svg`. It fails if the loiter does not
//! complete at its limit.

use std::error::Error;

use core::f64::consts::TAU;
use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::Turn;
use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit, PathState, VectorField};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.02;
/// The loiter radius, in meters.
const RADIUS: f64 = 40.0;
/// The vehicle's speed, in m/s.
const SPEED: f64 = 5.0;
/// The turns to fly.
const TURNS: f64 = 2.0;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:loiter]
    let orbit = Orbit::new(Vector2::zeros(), RADIUS, Turn::Positive)?;
    let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(TURNS))?;
    let mut law = VectorField::new(1.0, 0.1)?;
    // --8<-- [end:loiter]
    let autopilot = HeadingAutopilot::new(4.0)?;
    let still_air = Vector2::zeros();
    let mut vehicle = Unicycle::new(Vector2::zeros(), 0.0, SPEED, 1.0)?;
    let (mut track, mut turns, mut radius) = (Vec::new(), Vec::new(), Vec::new());
    let mut completed = None;
    for step in 0..10_000_u32 {
        let position = *vehicle.position();
        // --8<-- [start:step]
        let progress = loiter.update(&position, TIME_STEP)?;
        if progress.complete {
            completed = Some(progress);
            break;
        }
        let state = PathState::new(&vehicle.vehicle_state(&still_air), loiter.orbit())?;
        let setpoint = law.update(&state, TIME_STEP)?;
        // --8<-- [end:step]
        let time = f64::from(step) * TIME_STEP;
        track.push((position.x, position.y));
        turns.push((time, progress.turns));
        radius.push((time, position.norm()));
        let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading())?;
        vehicle.step(turn_rate, &still_air, TIME_STEP)?;
    }
    let completed = completed.ok_or("the loiter never completed")?;
    let circling = TURNS * TAU * RADIUS / SPEED;
    println!(
        "complete after {:.4} turns, {:.1} s",
        completed.turns, completed.elapsed
    );
    println!("two turns on the orbit alone take {circling:.1} s");
    let first_counted = turns
        .iter()
        .find(|(_, turns)| *turns != 0.0)
        .map_or(f64::NAN, |(time, _)| *time);
    println!("counting starts at {first_counted:.1} s");

    if options.figure {
        let circle = |radius: f64| {
            (0..=180_u32).map(move |step| {
                let bearing = f64::from(step) / 180.0 * TAU;
                (radius * bearing.cos(), radius * bearing.sin())
            })
        };
        let plan = Figure::new("first axis (m)", "second axis (m)")
            .equal_axes()
            .dashed("orbit", Color::Grey, circle(RADIUS))
            .dashed("half the radius", Color::Red, circle(RADIUS / 2.0))
            .line("vehicle", Color::Blue, track)
            .dots("start", Color::Black, [(0.0, 0.0)]);
        println!("wrote {}", plan.save("loiter")?.display());
        let end = completed.elapsed;
        let turns = Figure::new("time (s)", "turns counted")
            .legend(Corner::LowerRight)
            .dashed("limit", Color::Red, [(0.0, TURNS), (end, TURNS)])
            .line("", Color::Blue, turns);
        println!("wrote {}", save_panels("loiter_turns", &[turns])?.display());
    }

    require(
        (completed.turns - TURNS).abs() < 0.01,
        "the loiter completes at its limit",
    )?;
    require(
        radius
            .iter()
            .filter(|(time, _)| *time < first_counted - 2.0 * TIME_STEP)
            .all(|(_, radius)| *radius < RADIUS / 2.0),
        "no turn is counted inside half the radius",
    )?;
    Ok(())
}
