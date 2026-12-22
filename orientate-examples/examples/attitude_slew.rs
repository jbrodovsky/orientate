//! Pointing a rigid body at a list of targets, within body-rate limits.
//!
//! The mission is a list of orientations. `LegFollower` flies each leg as the fastest trapezoid
//! about one fixed axis and holds at every target, and a PD tracker with feedforward turns a rigid
//! body along it. It is the same `LegFollower` the arm uses, on `So3<f64, Right>` instead of
//! `Vector2`.
//!
//! Run it with `cargo run -p orientate-examples --example attitude_slew`. Add `-- --figure` to
//! redraw `docs/examples/figures/attitude_slew.svg`. It fails if a body rate exceeds its limit, the
//! mission does not complete or the pointing error grows too large.

use std::error::Error;

use estimate::manifold::Manifold;
use estimate::manifold::so3::{Right, So3};
use nalgebra::{UnitQuaternion, Vector3};
use orientate::{Guidance, Mission, Progress, SwitchingRule, Waypoint};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{AttitudeSample, Options, attitude_command, require};
use orientate_examples::legs::LegFollower;
use orientate_examples::plant::AttitudeDoubleIntegrator;

/// The time step, in seconds.
const TIME_STEP: f64 = 0.005;
/// The longest run, in steps: 200 s.
const MAX_STEPS: u32 = 40_000;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:mission]
    // Roll, pitch and yaw of each target, in degrees.
    let targets = [
        (0.0, -30.0, 60.0),
        (0.0, 45.0, 170.0),
        (0.0, 10.0, -150.0),
        (0.0, 0.0, 0.0),
    ];
    let mut mission = Mission::<So3<f64, Right>, 8>::new();
    for (roll, pitch, yaw) in
        targets.map(|(roll, pitch, yaw): (f64, f64, f64)| (roll.to_radians(), pitch.to_radians(), yaw.to_radians()))
    {
        let orientation = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(roll, pitch, yaw));
        // There within 0.1 deg, then 5 s of pointing.
        let waypoint = Waypoint::builder(orientation, 0.1_f64.to_radians()).hold_time(5.0);
        mission.push(waypoint.build()?)?;
    }
    let max_rate = Vector3::new(0.10, 0.15, 0.20); // rad/s about each body axis
    let max_angular_acceleration = Vector3::new(0.02, 0.03, 0.04); // rad/s²
    let mut law = LegFollower::new(
        mission,
        SwitchingRule::AcceptanceRadius,
        max_rate,
        max_angular_acceleration,
    )?;
    // --8<-- [end:mission]

    let mut body = AttitudeDoubleIntegrator::new(So3::identity())?;
    let mut samples = Vec::new();
    let mut to_target = Vec::new();
    let mut arrivals = Vec::new();
    for step in 0..MAX_STEPS {
        if law.is_complete() {
            break;
        }
        // --8<-- [start:loop]
        let setpoint = law.update(body.orientation(), TIME_STEP)?;
        let command = attitude_command(&setpoint, body.orientation(), body.angular_velocity());
        // --8<-- [end:loop]
        let sample = AttitudeSample {
            time: f64::from(step) * TIME_STEP,
            setpoint,
            orientation: *body.orientation(),
            angular_velocity: *body.angular_velocity(),
        };
        if let Some(progress) = law.progress() {
            if matches!(progress, Progress::Holding { index, .. } if index == arrivals.len()) {
                arrivals.push(sample.time);
            }
            let left = progress.target().boxminus(&sample.orientation).norm();
            to_target.push((sample.time, left.to_degrees()));
        }
        samples.push(sample);
        body.step(&command, TIME_STEP)?;
    }

    let mut from: So3<f64, Right> = So3::identity();
    println!("{:<8}{:>12}{:>14}", "target", "turn (deg)", "arrived (s)");
    for ((index, waypoint), arrival) in mission.waypoints().iter().enumerate().zip(&arrivals) {
        let turn = waypoint.configuration().boxminus(&from).norm();
        println!("{index:<8}{:>12.1}{arrival:>14.1}", turn.to_degrees());
        from = *waypoint.configuration();
    }
    let peak_rate = samples.iter().fold(Vector3::zeros(), |peak: Vector3<f64>, sample| {
        peak.sup(&sample.angular_velocity.abs())
    });
    println!(
        "peak body rates: {:.3}, {:.3}, {:.3} rad/s (limits {:.3}, {:.3}, {:.3})",
        peak_rate.x, peak_rate.y, peak_rate.z, max_rate.x, max_rate.y, max_rate.z
    );
    let largest_error = samples.iter().map(AttitudeSample::error_angle).fold(0.0, f64::max);
    println!("largest tracking error: {:.4} deg", largest_error.to_degrees());

    if options.figure {
        let end = samples.last().map_or(0.0, |sample| sample.time);
        let mut rates = Figure::new("time (s)", "body rate / its limit").legend(Corner::LowerRight);
        for (name, color, axis) in [
            ("x", Color::Blue, Vector3::x()),
            ("y", Color::Orange, Vector3::y()),
            ("z", Color::Green, Vector3::z()),
        ] {
            let limit = axis.dot(&max_rate);
            let scaled = samples
                .iter()
                .map(|sample| (sample.time, axis.dot(&sample.angular_velocity) / limit));
            rates = rates.line(name, color, scaled);
        }
        for bound in [1.0, -1.0] {
            rates = rates.dashed("", Color::Red, [(0.0, bound), (end, bound)]);
        }
        let pointing = Figure::new("time (s)", "angle to the target (deg)").line("", Color::Blue, to_target);
        println!("wrote {}", save_panels("attitude_slew", &[rates, pointing])?.display());
    }

    require(
        law.is_complete() && arrivals.len() == targets.len(),
        "the mission completes",
    )?;
    require(
        peak_rate.component_div(&max_rate).max() <= 1.001,
        "no body rate exceeds its limit by more than the tracker's 0.1%",
    )?;
    require(largest_error.to_degrees() < 0.01, "the body tracks to 0.01 deg")?;
    Ok(())
}
