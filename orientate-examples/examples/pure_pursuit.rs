//! Pure pursuit of a circular path, with a short and a long lookahead.
//!
//! The law steers for a goal point a lookahead distance ahead on the path, along the arc that
//! reaches it. A short lookahead turns onto the path hard, and a long one eases onto it.
//!
//! Run it with `cargo run -p orientate-examples --example pure_pursuit`. Add `-- --figure` to
//! redraw `docs/examples/figures/pure_pursuit.svg`. It fails if a run does not settle on the
//! orbit.

use std::error::Error;

use core::f64::consts::TAU;
use nalgebra::Vector2;
use orientate::vehicle::Turn;
use orientate::vehicle::path::{Orbit, PathState, PurePursuit};
use orientate_examples::figure::{Color, Figure};
use orientate_examples::harness::{Options, follow, require};
use orientate_examples::vehicle::{ConstantDrift, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The orbit's radius, in meters.
const RADIUS: f64 = 50.0;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:follow]
    let orbit = Orbit::new(Vector2::zeros(), RADIUS, Turn::Positive)?;
    let still_air = ConstantDrift::new(Vector2::zeros())?;
    let start = Unicycle::new(Vector2::new(-90.0, -80.0), 0.0, 5.0, 1.0)?;

    // Where the law aims first: a point on the orbit.
    let first_state = PathState::new(&start.vehicle_state(&Vector2::zeros()), &orbit)?;
    let goal_point = PurePursuit::new(50.0)?.goal_point(&first_state)?;

    let mut runs = Vec::new();
    for lookahead in [20.0, 50.0] {
        let mut law = PurePursuit::new(lookahead)?;
        runs.push((
            lookahead,
            follow(&mut law, &orbit, &still_air, &mut start.clone(), TIME_STEP, 8000)?,
        ));
    }
    // --8<-- [end:follow]
    println!("first goal point: ({:.1}, {:.1}) m", goal_point.x, goal_point.y);

    println!(
        "{:>14}{:>16}{:>24}{:>16}",
        "lookahead (m)", "on path by (s)", "peak turn rate (rad/s)", "final error (m)"
    );
    for (lookahead, samples) in &runs {
        let settled_at = samples
            .iter()
            .rfind(|sample| sample.cross_track_error.abs() > 0.5)
            .map_or(0.0, |sample| sample.time);
        let peak_rate = samples
            .iter()
            .map(|sample| sample.setpoint.course_rate.abs())
            .fold(0.0, f64::max);
        let last_error = samples.last().map_or(f64::NAN, |sample| sample.cross_track_error);
        println!("{lookahead:>14.0}{settled_at:>16.1}{peak_rate:>24.3}{last_error:>16.4}");
        require(last_error.abs() < 0.05, "pure pursuit settles on the orbit")?;
    }

    if options.figure {
        let circle = (0..=180_u32).map(|step| {
            let bearing = f64::from(step) / 180.0 * TAU;
            (RADIUS * bearing.cos(), RADIUS * bearing.sin())
        });
        let mut plan =
            Figure::new("first axis (m)", "second axis (m)")
                .equal_axes()
                .dashed("orbit", Color::Grey, circle);
        for ((lookahead, samples), color) in runs.iter().zip([Color::Blue, Color::Orange]) {
            plan = plan.line(
                &format!("lookahead {lookahead:.0} m"),
                color,
                samples.iter().map(|sample| (sample.position.x, sample.position.y)),
            );
        }
        let start = start.position();
        println!(
            "wrote {}",
            plan.dots("start", Color::Black, [(start.x, start.y)])
                .save("pure_pursuit")?
                .display()
        );
    }
    Ok(())
}
