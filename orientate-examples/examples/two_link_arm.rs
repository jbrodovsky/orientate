//! A planar 2-link arm moves between two joint configurations.
//!
//! The move is a synchronized trapezoid within per-joint speed and acceleration limits, played
//! by a `Sampler` to a PD tracker with feedforward. Every quarter second the example prints the
//! joints and the end effector; at the end it prints the tracking error in joint space and at
//! the end effector, and checks the reference and the arm against the joint limits.
//!
//! The joints move in step along a straight line in joint space, which is not a straight line
//! for the end effector: the example also reports how far the end effector strays from the
//! straight chord between its start and end.
//!
//! Run it with `cargo run -p orientate-examples --example two_link_arm`.

use nalgebra::Vector2;
use orientate::{Guidance, LinearSegment, Reference, Sampler, Setpoint};
use orientate_examples::arm::TwoLinkArm;
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::metrics::{AxisLimits, LimitMetrics, TrackingMetrics};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let time_step = 0.001;
    let (position_gain, velocity_gain) = (25.0, 10.0);

    // Joint ranges, speeds and accelerations of the arm, and lower limits to plan within.
    let joint_limits = AxisLimits::new(
        Vector2::new(-2.5, -2.6),
        Vector2::new(2.5, 2.6),
        Vector2::new(2.0, 2.5),
        Vector2::new(6.0, 8.0),
    )?;
    let planning_velocity = Vector2::new(1.5, 2.0);
    let planning_acceleration = Vector2::new(4.0, 6.0);

    let home = Vector2::<f64>::new(-0.5, 1.0);
    let target = Vector2::new(1.2, -0.8);
    let segment = LinearSegment::trapezoidal(home, target, planning_velocity, planning_acceleration)?;
    let mut sampler = Sampler::new(segment);
    let mut arm = TwoLinkArm::new(0.4, 0.3, home)?;

    let start_point = arm.end_effector()?;
    let end_point = arm.forward_kinematics(&target)?;
    let chord = end_point - start_point;
    let mut largest_stray: f64 = 0.0;
    let mut joint_history = Vec::new();
    let mut end_effector_history = Vec::new();

    let mut joint_tracking = TrackingMetrics::new();
    let mut end_effector_tracking = TrackingMetrics::new();
    let mut reference_limits = LimitMetrics::new(joint_limits);
    let mut arm_limits = LimitMetrics::new(joint_limits);

    println!(
        "Moving joints from ({:.2}, {:.2}) to ({:.2}, {:.2}) rad in {:.3} s",
        home.x,
        home.y,
        target.x,
        target.y,
        segment.duration()
    );
    println!("{:>6}  {:>16}  {:>18}", "t (s)", "joints (rad)", "end effector (m)");
    for step in 0..2500_u32 {
        let setpoint = sampler.update(&(), time_step)?;
        let acceleration = setpoint.acceleration
            + (setpoint.position - arm.joint_angles()) * position_gain
            + (setpoint.velocity - arm.joint_velocities()) * velocity_gain;

        let end_effector = arm.end_effector()?;
        joint_tracking.record(&setpoint.position, arm.joint_angles())?;
        end_effector_tracking.record(&arm.forward_kinematics(&setpoint.position)?, &end_effector)?;
        reference_limits.record(&setpoint)?;
        arm_limits.record(&Setpoint::new(
            *arm.joint_angles(),
            *arm.joint_velocities(),
            acceleration,
        ))?;
        // Distance from the chord: the part of the offset from the start across the chord, or the
        // whole offset if both poses put the end effector at the same point.
        let offset = end_effector - start_point;
        let stray = if chord.norm() > 0.0 {
            (offset.x * chord.y - offset.y * chord.x).abs() / chord.norm()
        } else {
            offset.norm()
        };
        largest_stray = largest_stray.max(stray);
        joint_history.push((f64::from(step) * time_step, *arm.joint_angles()));
        end_effector_history.push((end_effector.x, end_effector.y));

        if step.is_multiple_of(250) {
            let joints = arm.joint_angles();
            println!(
                "{:>6.2}  ({:>6.3}, {:>6.3})  ({:>7.4}, {:>7.4})",
                f64::from(step) * time_step,
                joints.x,
                joints.y,
                end_effector.x,
                end_effector.y
            );
        }
        arm.step(&acceleration, time_step)?;
    }
    // The state after the last step, which no command follows.
    arm_limits.record(&Setpoint::new(
        *arm.joint_angles(),
        *arm.joint_velocities(),
        Vector2::zeros(),
    ))?;

    let final_error = (arm.end_effector()? - end_point).norm();
    println!();
    println!(
        "Joint tracking error:        RMS {:.2e} rad, max {:.2e} rad",
        joint_tracking.rms_error().unwrap_or_default(),
        joint_tracking.max_error().unwrap_or_default()
    );
    println!(
        "End-effector tracking error: RMS {:.2e} m, max {:.2e} m, final {final_error:.2e} m",
        end_effector_tracking.rms_error().unwrap_or_default(),
        end_effector_tracking.max_error().unwrap_or_default()
    );
    for (name, limits) in [("Reference", &reference_limits), ("Arm", &arm_limits)] {
        let label = format!("{name} joint-limit violations:");
        println!("{label:<34}{} of {} samples", limits.violations(), limits.samples());
    }
    println!("End effector strays up to {largest_stray:.3} m from the straight chord");
    if figure::requested() {
        save_figures(&joint_history, &end_effector_history, &[start_point, end_point])?;
    }
    Ok(())
}

/// Draws the joint angles over time and the end effector's path beside the straight chord.
fn save_figures(
    joints: &[(f64, Vector2<f64>)],
    end_effector: &[(f64, f64)],
    chord: &[Vector2<f64>],
) -> std::io::Result<()> {
    Figure::new("time (s)", "joint angle (rad)")
        .line(
            "shoulder",
            Color::Blue,
            joints.iter().map(|(time, angles)| (*time, angles.x)),
        )
        .line(
            "elbow",
            Color::Orange,
            joints.iter().map(|(time, angles)| (*time, angles.y)),
        )
        .save("arm_joints")?;
    Figure::new("x (m)", "y (m)")
        .plan_view()
        .line(
            "straight chord",
            Color::Grey,
            chord.iter().map(|point| (point.x, point.y)),
        )
        .line("end effector", Color::Blue, end_effector.iter().copied())
        .save("arm_end_effector")?;
    Ok(())
}
