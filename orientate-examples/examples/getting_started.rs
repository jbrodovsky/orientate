//! The smallest complete program: plan a move, then ask for a setpoint every control step.
//!
//! Run with `cargo run -p orientate-examples --example getting_started`.

// --8<-- [start:program]
use nalgebra::Vector3;
use orientate::{Guidance, LinearSegment, Sampler};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Plan: three axes from one configuration to another, within per-axis limits.
    let start = Vector3::new(0.0_f64, 0.0, 0.0);
    let goal = Vector3::new(1.0, -0.5, 0.25);
    let max_velocity = Vector3::repeat(0.5);
    let max_acceleration = Vector3::repeat(1.0);
    let segment = LinearSegment::minimum_jerk_with_limits(start, goal, max_velocity, max_acceleration)?;

    // Guide: one setpoint per control step, for your controller to track.
    let mut guidance = Sampler::new(segment);
    let time_step = 0.01;
    let mut setpoint = guidance.update(&(), time_step)?;
    while !guidance.is_complete() {
        setpoint = guidance.update(&(), time_step)?;
    }

    let [x, y, z] = [setpoint.position.x, setpoint.position.y, setpoint.position.z];
    println!("arrived at ({x}, {y}, {z}) after {:.2} s", guidance.elapsed());
    Ok(())
}
// --8<-- [end:program]
