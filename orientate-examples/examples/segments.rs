//! Straight-line moves: three joints under per-axis limits, and an orientation slew.

use core::f64::consts::FRAC_PI_2;

use nalgebra::{UnitQuaternion, Vector3};
use orientate::{GuidanceError, LinearSegment, Reference, Setpoint};
use orientate_examples::figure::{self, Color, Figure};

/// Points per curve.
const SAMPLES: u32 = 300;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:joints]
    let start = Vector3::zeros();
    let goal = Vector3::new(1.5_f64, -0.8, 0.4);
    let max_velocity = Vector3::new(1.0, 1.0, 1.0);
    let max_acceleration = Vector3::new(2.0, 2.0, 2.0);
    let joints = LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration)?;
    // --8<-- [end:joints]

    // --8<-- [start:attitude]
    let level = UnitQuaternion::identity();
    let turned = UnitQuaternion::from_euler_angles(0.4, -0.3, FRAC_PI_2);
    // Body-rate and angular-acceleration limits, about each body axis.
    let max_rate = Vector3::repeat(0.8);
    let max_angular_acceleration = Vector3::repeat(1.0);
    let slew = LinearSegment::minimum_jerk_with_limits(level, turned, max_rate, max_angular_acceleration)?;
    // --8<-- [end:attitude]

    println!(
        "joints: {:.3} s, slew: {:.3} s through {:.3} rad",
        joints.duration(),
        slew.duration(),
        slew.displacement().norm()
    );
    if figure::requested() {
        joint_figures(&sample(&joints)?)?;
        slew_figures(&sample(&slew)?)?;
    }
    Ok(())
}

/// Samples a reference over its whole duration.
fn sample<R: Reference<Scalar = f64>>(reference: &R) -> Result<Vec<(f64, R::Setpoint)>, GuidanceError> {
    (0..=SAMPLES)
        .map(|index| {
            let time = reference.duration() * f64::from(index) / f64::from(SAMPLES);
            Ok((time, reference.sample(time)?))
        })
        .collect()
}

/// Joint positions and velocities against time.
fn joint_figures(run: &[(f64, Setpoint<Vector3<f64>>)]) -> std::io::Result<()> {
    let axes = [
        ("axis 1", Color::Blue),
        ("axis 2", Color::Orange),
        ("axis 3", Color::Green),
    ];
    let mut position = Figure::new("time (s)", "position (rad)");
    let mut velocity = Figure::new("time (s)", "velocity (rad/s)");
    for (axis, (label, color)) in axes.into_iter().enumerate() {
        let component = |vector: &Vector3<f64>| vector.get(axis).copied().unwrap_or_default();
        position = position.line(
            label,
            color,
            run.iter().map(|(time, sp)| (*time, component(&sp.position))),
        );
        velocity = velocity.line(
            label,
            color,
            run.iter().map(|(time, sp)| (*time, component(&sp.velocity))),
        );
    }
    position.save("segment_position")?;
    velocity.save("segment_velocity")?;
    Ok(())
}

/// Euler angles and body-rate magnitude of the slew against time.
fn slew_figures(run: &[(f64, Setpoint<UnitQuaternion<f64>>)]) -> std::io::Result<()> {
    let euler = || run.iter().map(|(time, sp)| (*time, sp.position.euler_angles()));
    Figure::new("time (s)", "angle (rad)")
        .line("roll", Color::Blue, euler().map(|(time, angles)| (time, angles.0)))
        .line("pitch", Color::Orange, euler().map(|(time, angles)| (time, angles.1)))
        .line("yaw", Color::Green, euler().map(|(time, angles)| (time, angles.2)))
        .save("slew_angles")?;
    Figure::new("time (s)", "body rate (rad/s)")
        .line(
            "magnitude",
            Color::Blue,
            run.iter().map(|(time, sp)| (*time, sp.velocity.norm())),
        )
        .save("slew_rate")?;
    Ok(())
}
