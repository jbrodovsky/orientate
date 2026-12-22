//! An attitude slew tracked in closed loop: a rigid body with a PD tracker and feedforward.

use nalgebra::{UnitQuaternion, Vector3};
use orientate::{Configuration, Guidance, LinearSegment, Reference, Sampler};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::times;
use orientate_examples::plant::AttitudeDoubleIntegrator;

/// The control step, in seconds.
const TIME_STEP: f64 = 0.01;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:plan]
    let initial = UnitQuaternion::from_euler_angles(0.0, 0.0, 0.0);
    let target = UnitQuaternion::from_euler_angles(0.8, -0.5, 2.0);
    let slew = LinearSegment::minimum_jerk_with_limits(initial, target, Vector3::repeat(0.6), Vector3::repeat(0.8))?;
    let mut guidance = Sampler::new(slew);
    // --8<-- [end:plan]

    // The body starts 0.15 rad off the reference.
    let mut body = AttitudeDoubleIntegrator::new(initial * UnitQuaternion::from_scaled_axis(Vector3::x() * 0.15))?;
    let mut remaining = Vec::new();
    let mut tracking = Vec::new();
    let end = slew.duration() + 2.0;
    for time in times(end, TIME_STEP) {
        // --8<-- [start:track]
        let setpoint = guidance.update(&(), TIME_STEP)?;
        // The attitude error lives in the tangent space: a rotation vector in the body frame.
        let error = setpoint.position.difference(body.orientation());
        let command = setpoint.acceleration + error * 16.0 + (setpoint.velocity - body.angular_velocity()) * 8.0;
        body.step(&command, TIME_STEP)?;
        // --8<-- [end:track]
        remaining.push((time, body.orientation().angle_to(&target)));
        tracking.push((time, body.orientation().angle_to(&setpoint.position)));
    }
    let last = remaining.last().map_or(f64::NAN, |point| point.1);
    println!("angle to the target after {end:.1} s: {last:.2e} rad");
    if figure::requested() {
        Figure::new("time (s)", "angle to target (rad)")
            .line("body", Color::Blue, remaining)
            .save("attitude_remaining")?;
        Figure::new("time (s)", "tracking error (rad)")
            .line("body against reference", Color::Orange, tracking)
            .save("attitude_tracking")?;
    }
    Ok(())
}
