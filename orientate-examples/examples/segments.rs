//! A straight-line move of three axes within per-axis limits, played by a `Sampler`.
//!
//! The axis that needs longest sets the pace and the others move proportionally slower, so all
//! three start, cruise and stop together. A PD tracker with feedforward follows the setpoints on
//! a double integrator.
//!
//! Run it with `cargo run -p orientate-examples --example segments`. Add `-- --figure` to redraw
//! `docs/examples/figures/segments.svg`. It fails if an axis exceeds its limits or the axes fall
//! out of step.

use std::error::Error;

use nalgebra::Vector3;
use orientate::{LinearSegment, Reference, Sampler};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require, track};
use orientate_examples::plant::DoubleIntegrator;

/// The time step, in seconds.
const TIME_STEP: f64 = 0.001;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:segment]
    let start = Vector3::new(0.0, 0.0, 0.5);
    let goal = Vector3::new(2.0, -1.0, 0.8);
    let max_velocity = Vector3::new(1.0, 0.8, 0.5); // m/s
    let max_acceleration = Vector3::new(2.0, 1.5, 1.0); // m/s²
    let segment = LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration)?;

    // The sampler is the guidance law: one setpoint per control step.
    let mut sampler = Sampler::new(segment);
    let mut plant = DoubleIntegrator::new(start)?;
    let samples = track(&mut sampler, &mut plant, TIME_STEP, 3500)?;
    // --8<-- [end:segment]

    let mut peak_velocity = Vector3::zeros();
    let mut peak_acceleration = Vector3::zeros();
    let mut largest_error: f64 = 0.0;
    let mut largest_stray: f64 = 0.0;
    let displacement = goal - start;
    for sample in &samples {
        peak_velocity = peak_velocity.sup(&sample.setpoint.velocity.abs());
        peak_acceleration = peak_acceleration.sup(&sample.setpoint.acceleration.abs());
        largest_error = largest_error.max((sample.setpoint.position - sample.position).norm());
        // The distance of the setpoint from the straight line.
        let stray = (sample.setpoint.position - start).cross(&displacement).norm() / displacement.norm();
        largest_stray = largest_stray.max(stray);
    }
    println!("duration: {:.3} s", segment.duration());
    println!(
        "{:<6}{:>12}{:>12}{:>16}{:>12}",
        "axis", "peak speed", "limit", "peak accel.", "limit"
    );
    for (axis, (((speed, speed_limit), acceleration), acceleration_limit)) in peak_velocity
        .iter()
        .zip(max_velocity.iter())
        .zip(peak_acceleration.iter())
        .zip(max_acceleration.iter())
        .enumerate()
    {
        println!("{axis:<6}{speed:>12.3}{speed_limit:>12.3}{acceleration:>16.3}{acceleration_limit:>12.3}");
    }
    println!("largest tracking error: {:.2} mm", largest_error * 1000.0);

    if options.figure {
        let mut position = Figure::new("time (s)", "position (m)");
        let mut velocity = Figure::new("time (s)", "velocity (m/s)").legend(Corner::UpperRight);
        let mut scaled = Figure::new("time (s)", "speed / its limit").legend(Corner::MiddleRight);
        let axes = [
            ("axis 0", Color::Blue, Vector3::x()),
            ("axis 1", Color::Orange, Vector3::y()),
            ("axis 2", Color::Green, Vector3::z()),
        ];
        for (name, color, axis) in axes {
            position = position.line(
                name,
                color,
                samples
                    .iter()
                    .map(|sample| (sample.time, axis.dot(&sample.setpoint.position))),
            );
            velocity = velocity.line(
                "",
                color,
                samples
                    .iter()
                    .map(|sample| (sample.time, axis.dot(&sample.setpoint.velocity))),
            );
            let limit = axis.dot(&max_velocity);
            scaled = scaled.line(
                "",
                color,
                samples
                    .iter()
                    .map(|sample| (sample.time, axis.dot(&sample.setpoint.velocity).abs() / limit)),
            );
        }
        scaled = scaled.dashed("limit", Color::Red, [(0.0, 1.0), (3.5, 1.0)]);
        println!(
            "wrote {}",
            save_panels("segments", &[position, velocity, scaled])?.display()
        );
    }

    let tolerance = 1.0 + 1e-12;
    require(
        peak_velocity <= max_velocity * tolerance && peak_acceleration <= max_acceleration * tolerance,
        "no axis exceeds its limits",
    )?;
    require(
        (peak_velocity.x - max_velocity.x).abs() < 1e-9,
        "axis 0 reaches its speed limit",
    )?;
    require(largest_stray < 1e-12, "the setpoints stay on the straight line")?;
    require(largest_error < 0.005, "the plant tracks the setpoints to 5 mm")?;
    Ok(())
}
