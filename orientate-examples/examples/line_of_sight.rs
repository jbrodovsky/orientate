//! Line-of-sight guidance onto a line, with a short and a long lookahead.
//!
//! In still air the cross-track error has a closed-form convergence rate, exponential with time
//! constant $\Delta / U$ once close. The example compares the simulated error with it.
//!
//! Run it with `cargo run -p orientate-examples --example line_of_sight`. Add `-- --figure` to
//! redraw `docs/examples/figures/line_of_sight.svg`. It fails if the measured time constant is more
//! than 2% off.

use std::error::Error;

use nalgebra::Vector2;
use orientate::vehicle::path::{Line, LineOfSight};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{FollowingSample, Options, follow, require};
use orientate_examples::vehicle::{ConstantDrift, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The vehicle's speed $U$, in m/s.
const SPEED: f64 = 5.0;

/// The time constant of the decay between 0.5 m and 0.05 m, from the samples.
fn time_constant(samples: &[FollowingSample]) -> Option<f64> {
    let reaches = |error: f64| samples.iter().find(|sample| sample.cross_track_error.abs() <= error);
    let (early, late) = (reaches(0.5)?, reaches(0.05)?);
    Some((late.time - early.time) / (early.cross_track_error / late.cross_track_error).ln())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:follow]
    let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(200.0, 0.0))?;
    let still_air = ConstantDrift::new(Vector2::zeros())?;
    let mut runs = Vec::new();
    for lookahead in [10.0, 30.0] {
        let mut law = LineOfSight::new(lookahead)?;
        // 40 m off the line, moving parallel to it.
        let mut vehicle = Unicycle::new(Vector2::new(0.0, 40.0), 0.0, SPEED, 1.0)?;
        runs.push((
            lookahead,
            follow(&mut law, &line, &still_air, &mut vehicle, TIME_STEP, 6000)?,
        ));
    }
    // --8<-- [end:follow]

    println!(
        "{:>14}{:>20}{:>20}",
        "lookahead (m)", "time constant (s)", "predicted (s)"
    );
    for (lookahead, samples) in &runs {
        let measured = time_constant(samples).ok_or("the vehicle never reached the line")?;
        let predicted = lookahead / SPEED;
        println!("{lookahead:>14.0}{measured:>20.3}{predicted:>20.3}");
        require(
            (measured - predicted).abs() < 0.02 * predicted,
            "the error decays with time constant lookahead / speed",
        )?;
    }

    if options.figure {
        let mut plan = Figure::new("first axis (m)", "second axis (m)")
            .legend(Corner::UpperRight)
            .dashed("line", Color::Grey, [(0.0, 0.0), (200.0, 0.0)]);
        let mut course = Figure::new("time (s)", "commanded course (deg)").legend(Corner::LowerRight);
        for ((lookahead, samples), color) in runs.iter().zip([Color::Blue, Color::Orange]) {
            let name = format!("lookahead {lookahead:.0} m");
            plan = plan.line(
                &name,
                color,
                samples.iter().map(|sample| (sample.position.x, sample.position.y)),
            );
            course = course.line(
                &name,
                color,
                samples
                    .iter()
                    .map(|sample| (sample.time, sample.setpoint.course.to_degrees())),
            );
        }
        println!("wrote {}", save_panels("line_of_sight", &[plan, course])?.display());
    }
    Ok(())
}
