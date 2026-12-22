//! Line-of-sight guidance with and without an integral, in a steady cross current.
//!
//! The autopilot steers the heading, so in a current the vehicle crabs. LOS settles off the line,
//! where the offset supplies the crab angle, at $\Delta w / \sqrt{U^2 - w^2}$. ILOS learns the crab
//! angle and settles on the line.
//!
//! Run it with `cargo run -p orientate-examples --example integral_line_of_sight`. Add
//! `-- --figure` to redraw `docs/examples/figures/integral_line_of_sight.svg`. It fails if either
//! law settles anywhere else.

use std::error::Error;

use nalgebra::Vector2;
use orientate::vehicle::path::{IntegralLineOfSight, Line, LineOfSight};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, follow, require};
use orientate_examples::vehicle::{ConstantDrift, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The steps simulated: 200 s.
const STEPS: u32 = 20_000;
/// The vehicle's speed through the water $U$, in m/s.
const SPEED: f64 = 5.0;
/// The current's speed across the line $w$, in m/s.
const CURRENT: f64 = 1.5;
/// The lookahead distance $\Delta$, in meters.
const LOOKAHEAD: f64 = 20.0;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:follow]
    let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(1.0, 0.0))?;
    let current = ConstantDrift::new(Vector2::new(0.0, CURRENT))?;
    let start = Unicycle::new(Vector2::new(0.0, -20.0), 0.0, SPEED, 1.0)?;

    let mut line_of_sight = LineOfSight::new(LOOKAHEAD)?;
    let plain = follow(
        &mut line_of_sight,
        &line,
        &current,
        &mut start.clone(),
        TIME_STEP,
        STEPS,
    )?;

    let mut integral = IntegralLineOfSight::new(LOOKAHEAD, 1.0)?;
    let corrected = follow(&mut integral, &line, &current, &mut start.clone(), TIME_STEP, STEPS)?;
    // --8<-- [end:follow]

    let settled = |samples: &[orientate_examples::harness::FollowingSample]| {
        samples
            .last()
            .map(|sample| sample.cross_track_error)
            .ok_or("no samples")
    };
    let predicted = LOOKAHEAD * CURRENT / (SPEED * SPEED - CURRENT * CURRENT).sqrt();
    let (plain_error, corrected_error) = (settled(&plain)?, settled(&corrected)?);
    println!("LOS settles {plain_error:.3} m off the line (predicted {predicted:.3} m)");
    println!("ILOS settles {corrected_error:.4} m off the line");
    let crab = corrected.last().map_or(0.0, |sample| sample.heading.to_degrees());
    println!("ILOS heading: {crab:.1} deg, crabbing into the current");

    if options.figure {
        let mut error = Figure::new("time (s)", "cross-track error (m)")
            .legend(Corner::LowerRight)
            .dashed(
                "predicted LOS offset",
                Color::Red,
                [(0.0, predicted), (200.0, predicted)],
            );
        let mut heading = Figure::new("time (s)", "heading (deg)").legend(Corner::UpperRight);
        for (name, color, samples) in [("LOS", Color::Orange, &plain), ("ILOS", Color::Blue, &corrected)] {
            error = error.line(
                name,
                color,
                samples.iter().map(|sample| (sample.time, sample.cross_track_error)),
            );
            heading = heading.line(
                name,
                color,
                samples.iter().map(|sample| (sample.time, sample.heading.to_degrees())),
            );
        }
        println!(
            "wrote {}",
            save_panels("integral_line_of_sight", &[error, heading])?.display()
        );
    }

    require(
        (plain_error - predicted).abs() < 0.01,
        "LOS settles at the predicted offset",
    )?;
    require(corrected_error.abs() < 0.01, "ILOS settles on the line")?;
    Ok(())
}
