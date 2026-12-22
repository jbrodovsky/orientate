//! A turn between two orientations along the shortest arc, within body-rate limits.
//!
//! The same `LinearSegment` as for vectors, on `So3<f64, Right>`: the body turns about one fixed
//! axis, so its rates keep a constant ratio. Interpolating the Euler angles between the same two
//! orientations turns through a larger angle on the way.
//!
//! Run it with `cargo run -p orientate-examples --example orientation`. Add `-- --figure` to redraw
//! `docs/examples/figures/orientation.svg`. It fails if a body rate exceeds its limit or the
//! segment is not the shortest way.

use std::error::Error;

use estimate::manifold::Manifold;
use estimate::manifold::so3::{Right, So3};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orientate::{LinearSegment, Reference, Sampler};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{AttitudeSample, Options, require, track_attitude};
use orientate_examples::plant::AttitudeDoubleIntegrator;

/// The time step, in seconds.
const TIME_STEP: f64 = 0.001;

/// Roll, pitch and yaw at the start, in radians.
const START: (f64, f64, f64) = (0.0, 0.2, 0.0);
/// Roll, pitch and yaw at the goal, in radians.
const GOAL: (f64, f64, f64) = (2.0, 0.0, 2.2);

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:segment]
    let start: So3<f64, Right> =
        So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(START.0, START.1, START.2));
    let goal: So3<f64, Right> = So3::from_unit_quaternion(UnitQuaternion::from_euler_angles(GOAL.0, GOAL.1, GOAL.2));
    let max_rate = Vector3::new(1.0, 1.0, 0.6); // rad/s about each body axis
    let max_angular_acceleration = Vector3::new(1.0, 1.0, 0.5); // rad/s²
    let segment = LinearSegment::trapezoidal(start, goal, max_rate, max_angular_acceleration)?;

    // The rotation vector from start to goal: its norm is the angle turned through.
    let turn = goal.boxminus(&start);
    println!(
        "turn: {:.1} deg in {:.2} s",
        turn.norm().to_degrees(),
        segment.duration()
    );
    // --8<-- [end:segment]

    let mut body = AttitudeDoubleIntegrator::new(start)?;
    let samples = track_attitude(&mut Sampler::new(segment), &mut body, TIME_STEP, 6000)?;

    // The angle turned through so far, on the segment and when interpolating Euler angles.
    let (mut slerp_travel, mut euler_travel) = (0.0, 0.0);
    let (mut slerp_trace, mut euler_trace) = (Vec::new(), Vec::new());
    let (mut last_slerp, mut last_euler) = (start, *start.unit_quaternion());
    for sample in &samples {
        let fraction = sample.setpoint.position.boxminus(&start).norm() / turn.norm();
        let blend = |from: f64, to: f64| from + (to - from) * fraction;
        let euler =
            UnitQuaternion::from_euler_angles(blend(START.0, GOAL.0), blend(START.1, GOAL.1), blend(START.2, GOAL.2));
        slerp_travel += sample.setpoint.position.boxminus(&last_slerp).norm();
        euler_travel += last_euler.angle_to(&euler);
        slerp_trace.push((sample.time, slerp_travel.to_degrees()));
        euler_trace.push((sample.time, euler_travel.to_degrees()));
        (last_slerp, last_euler) = (sample.setpoint.position, euler);
    }
    println!(
        "angle turned through: {:.1} deg along the segment, {:.1} deg interpolating Euler angles",
        slerp_travel.to_degrees(),
        euler_travel.to_degrees()
    );
    let peak_rate = samples.iter().fold(Vector3::zeros(), |peak: Vector3<f64>, sample| {
        peak.sup(&sample.setpoint.velocity.abs())
    });
    println!(
        "peak body rates: {:.3}, {:.3}, {:.3} rad/s",
        peak_rate.x, peak_rate.y, peak_rate.z
    );
    let largest_error = samples.iter().map(AttitudeSample::error_angle).fold(0.0, f64::max);
    println!("largest tracking error: {:.3} deg", largest_error.to_degrees());

    if options.figure {
        let mut rates = Figure::new("time (s)", "body rate / its limit").legend(Corner::MiddleRight);
        for (name, color, axis) in [
            ("x", Color::Blue, Vector3::x()),
            ("y", Color::Orange, Vector3::y()),
            ("z", Color::Green, Vector3::z()),
        ] {
            let limit = axis.dot(&max_rate);
            rates = rates.line(
                name,
                color,
                samples
                    .iter()
                    .map(|sample| (sample.time, axis.dot(&sample.setpoint.velocity) / limit)),
            );
        }
        rates = rates.dashed("limit", Color::Red, [(0.0, 1.0), (6.0, 1.0)]);
        let travel = Figure::new("time (s)", "angle turned (deg)")
            .legend(Corner::LowerRight)
            .line("segment (shortest arc)", Color::Blue, slerp_trace)
            .line("interpolated Euler angles", Color::Orange, euler_trace);
        println!("wrote {}", save_panels("orientation", &[rates, travel])?.display());
    }

    require(
        peak_rate.component_div(&max_rate).max() <= 1.0 + 1e-12,
        "no body rate exceeds its limit",
    )?;
    require(
        (slerp_travel - turn.norm()).abs() < 1e-6,
        "the segment is the shortest arc",
    )?;
    require(
        euler_travel > slerp_travel,
        "interpolating Euler angles turns through more",
    )?;
    // -q is the same rotation as q, so it is the same move.
    let same = LinearSegment::trapezoidal(
        start,
        So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::from(
            -goal.unit_quaternion().coords,
        ))),
        max_rate,
        max_angular_acceleration,
    )?;
    require(
        (same.duration() - segment.duration()).abs() < 1e-9,
        "q and -q give the same move",
    )?;
    require(largest_error < 0.01, "the body tracks the segment to 0.01 rad")?;
    Ok(())
}
