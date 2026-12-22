//! Guidance on a configuration space of your own: a planar pose, position and heading.
//!
//! `PlanarPose` implements `Configuration` in about thirty lines, and then segments, missions and
//! `LegFollower` run on it unchanged. The mission turns through the heading where the angle wraps
//! from 180 to -180 degrees. Treating the pose as a plain `Vector3` instead turns the long way
//! round.
//!
//! Run it with `cargo run -p orientate-examples --example planar_pose`. Add `-- --figure` to redraw
//! `docs/examples/figures/planar_pose.svg` and `planar_pose_heading.svg`. It fails if the pose
//! version turns the long way, or the vector version does not.

use std::error::Error;

use nalgebra::{Vector2, Vector3};
use orientate::{Configuration, Guidance, GuidanceError, Mission, Setpoint, SwitchingRule, Waypoint};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::legs::LegFollower;
use orientate_examples::pose::PlanarPose;

/// The time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The longest run, in steps: 100 s.
const MAX_STEPS: u32 = 10_000;

/// The mission: first axis (m), second axis (m) and heading (deg) of each pose.
const POSES: [(f64, f64, f64); 4] = [
    (4.0, 0.0, 90.0),
    (4.0, 3.0, 170.0),
    (0.0, 3.0, -170.0),
    (0.0, 0.5, -90.0),
];

/// One step: the time and the setpoint.
type Samples<C> = Vec<(f64, Setpoint<C>)>;

// --8<-- [start:run]
/// Flies the mission with a holonomic robot, in any configuration space with three axes.
fn run<C>(poses: &[C]) -> Result<Samples<C>, GuidanceError>
where
    C: Configuration<Scalar = f64, Tangent = Vector3<f64>>,
{
    let mut mission = Mission::<C, 8>::new();
    for pose in poses {
        mission.push(Waypoint::new(*pose, 0.01)?)?;
    }
    // 1 m/s along each axis, and 45 deg/s.
    let max_velocity = Vector3::new(1.0, 1.0, 45_f64.to_radians());
    let max_acceleration = Vector3::new(1.0, 1.0, 90_f64.to_radians());
    let mut law = LegFollower::new(mission, SwitchingRule::AcceptanceRadius, max_velocity, max_acceleration)?;

    let (mut pose, mut velocity) = (C::origin(), Vector3::zeros());
    let mut samples = Vec::new();
    for step in 0..MAX_STEPS {
        if law.is_complete() {
            break;
        }
        let setpoint = law.update(&pose, TIME_STEP)?;
        // A PD tracker with feedforward: the error is a difference in the space itself.
        let command =
            setpoint.acceleration + setpoint.position.difference(&pose) * 25.0 + (setpoint.velocity - velocity) * 10.0;
        velocity += command * TIME_STEP;
        pose = pose.retract(&(velocity * TIME_STEP));
        samples.push((f64::from(step) * TIME_STEP, setpoint));
    }
    Ok(samples)
}
// --8<-- [end:run]

/// The angle turned through by time, in degrees, starting from zero.
fn heading_travel<C: Configuration<Scalar = f64, Tangent = Vector3<f64>>>(samples: &Samples<C>) -> Vec<(f64, f64)> {
    let mut turned = 0.0_f64;
    samples
        .iter()
        .map(|(time, setpoint)| {
            turned += setpoint.velocity.z * TIME_STEP;
            (*time, turned.to_degrees())
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:compare]
    let poses =
        POSES.map(|(first, second, heading)| PlanarPose::new(Vector2::new(first, second), heading.to_radians()));
    let vectors = POSES.map(|(first, second, heading)| Vector3::new(first, second, heading.to_radians()));
    let on_poses = run(&poses)?;
    let on_vectors = run(&vectors)?;
    // --8<-- [end:compare]

    let (pose_travel, vector_travel) = (heading_travel(&on_poses), heading_travel(&on_vectors));
    let summary = |travel: &[(f64, f64)]| travel.last().copied().ok_or("the run has no samples");
    let (pose_time, pose_turn) = summary(&pose_travel)?;
    let (vector_time, vector_turn) = summary(&vector_travel)?;
    println!("{:<14}{:>10}{:>20}", "", "time (s)", "net turn (deg)");
    println!("{:<14}{pose_time:>10.2}{pose_turn:>20.1}", "PlanarPose");
    println!("{:<14}{vector_time:>10.2}{vector_turn:>20.1}", "Vector3");

    if options.figure {
        let mut plan = Figure::new("first axis (m)", "second axis (m)").equal_axes().line(
            "path",
            Color::Blue,
            on_poses
                .iter()
                .map(|(_, setpoint)| (setpoint.position.position().x, setpoint.position.position().y)),
        );
        // The heading every 0.75 s, as a short line from the robot.
        for (index, (_, setpoint)) in on_poses.iter().step_by(75).enumerate() {
            let (tail, heading) = (setpoint.position.position(), setpoint.position.heading());
            let nose = tail + Vector2::new(heading.cos(), heading.sin()) * 0.35;
            let label = if index == 0 { "heading" } else { "" };
            plan = plan.line(label, Color::Orange, [(tail.x, tail.y), (nose.x, nose.y)]);
        }
        plan = plan.legend(Corner::Center).dots(
            "waypoint",
            Color::Black,
            POSES.map(|(first, second, _)| (first, second)),
        );
        println!("wrote {}", plan.save("planar_pose")?.display());
        let heading = Figure::new("time (s)", "angle turned (deg)")
            .legend(Corner::LowerLeft)
            .line("PlanarPose", Color::Blue, pose_travel)
            .line("Vector3", Color::Orange, vector_travel);
        println!("wrote {}", save_panels("planar_pose_heading", &[heading])?.display());
    }

    require(
        (pose_turn - 270.0).abs() < 1.0,
        "the pose turns 270 deg, always the short way",
    )?;
    require(
        (vector_turn + 90.0).abs() < 1.0,
        "the vector unwinds the long way, to -90 deg",
    )?;
    require(pose_time < vector_time, "the short way is faster")?;
    Ok(())
}
