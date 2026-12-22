//! Passing through via points in motion, with cubic and quintic interpolation.
//!
//! One axis passes through two points without stopping. Both interpolations hit every point at its
//! time and with its velocity. The cubic's acceleration jumps at each point; the quintic's does
//! not.
//!
//! Run it with `cargo run -p orientate-examples --example via_points`. Add `-- --figure` to redraw
//! `docs/examples/figures/via_points.svg`. It fails if a point is missed or the quintic's
//! acceleration jumps.

use std::error::Error;

use nalgebra::Vector1;
use orientate::{GuidanceError, Interpolation, Reference, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};

/// Samples per second of the curves.
const SAMPLES_PER_SECOND: f64 = 500.0;

/// The via points under one interpolation.
type Via = ViaPoints<Vector1<f64>, 8>;

/// A reference's setpoints, each with its time.
type Samples = Vec<(f64, Setpoint<Vector1<f64>>)>;

/// Samples a reference over its duration, with a little of the hold at the end.
fn sample(reference: &Via) -> Result<Samples, GuidanceError> {
    (0..=2100_u32)
        .map(|step| f64::from(step) / SAMPLES_PER_SECOND)
        .map(|time| Ok((time, reference.sample(time)?)))
        .collect()
}

/// The acceleration's jump across an instant.
fn acceleration_jump(reference: &Via, time: f64) -> Result<f64, GuidanceError> {
    let (before, after) = (reference.sample(time - 1e-9)?, reference.sample(time + 1e-9)?);
    Ok((after.acceleration.x - before.acceleration.x).abs())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:via_points]
    // Time, position and velocity of each point. The first and last are at rest.
    let points =
        [(0.0, 0.0, 0.0), (1.0, 0.6, 0.3), (2.5, 1.5, 0.2), (4.0, 1.0, 0.0)].map(|(time, position, velocity)| {
            TrajectoryPoint::new(
                time,
                Setpoint::new(Vector1::new(position), Vector1::new(velocity), Vector1::new(0.0)),
            )
        });
    // Room for 8 points, stored in place: no allocation.
    let trajectory = Trajectory::<Vector1<f64>, 8>::from_points(&points)?;
    let cubic = ViaPoints::new(trajectory, Interpolation::Cubic)?;
    let quintic = ViaPoints::new(trajectory, Interpolation::Quintic)?;
    // --8<-- [end:via_points]

    let runs = [
        ("cubic", Color::Orange, sample(&cubic)?),
        ("quintic", Color::Blue, sample(&quintic)?),
    ];
    let interior = [1.0, 2.5];
    println!(
        "{:<10}{:>14}{:>16}{:>22}",
        "", "peak speed", "peak accel.", "accel. jump at 1 s"
    );
    for ((name, _, samples), reference) in runs.iter().zip([&cubic, &quintic]) {
        let peak = |value: fn(&Setpoint<Vector1<f64>>) -> f64| {
            samples
                .iter()
                .map(|(_, setpoint)| value(setpoint).abs())
                .fold(0.0, f64::max)
        };
        println!(
            "{name:<10}{:>14.3}{:>16.3}{:>22.3}",
            peak(|setpoint| setpoint.velocity.x),
            peak(|setpoint| setpoint.acceleration.x),
            acceleration_jump(reference, 1.0)?
        );
    }

    if options.figure {
        let mut position = Figure::new("time (s)", "position (m)").legend(Corner::LowerRight);
        let mut velocity = Figure::new("time (s)", "velocity (m/s)");
        let mut acceleration = Figure::new("time (s)", "acceleration (m/s²)");
        for (name, color, samples) in &runs {
            position = position.line(
                name,
                *color,
                samples.iter().map(|(time, setpoint)| (*time, setpoint.position.x)),
            );
            velocity = velocity.line(
                "",
                *color,
                samples.iter().map(|(time, setpoint)| (*time, setpoint.velocity.x)),
            );
            acceleration = acceleration.line(
                "",
                *color,
                samples.iter().map(|(time, setpoint)| (*time, setpoint.acceleration.x)),
            );
        }
        position = position.dots(
            "via point",
            Color::Black,
            points.iter().map(|point| (point.time, point.setpoint.position.x)),
        );
        velocity = velocity.dots(
            "",
            Color::Black,
            points.iter().map(|point| (point.time, point.setpoint.velocity.x)),
        );
        println!(
            "wrote {}",
            save_panels("via_points", &[position, velocity, acceleration])?.display()
        );
    }

    for (name, reference) in [("cubic", &cubic), ("quintic", &quintic)] {
        for point in &points {
            let sample = reference.sample(point.time)?;
            require(
                sample.position == point.setpoint.position && sample.velocity == point.setpoint.velocity,
                &format!("the {name} passes through the point at {} s", point.time),
            )?;
        }
    }
    for time in interior {
        require(
            acceleration_jump(&cubic, time)? > 0.1,
            "the cubic's acceleration jumps at a via point",
        )?;
        require(
            acceleration_jump(&quintic, time)? < 1e-6,
            "the quintic's acceleration does not",
        )?;
    }
    Ok(())
}
