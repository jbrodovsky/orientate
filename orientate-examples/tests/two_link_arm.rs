//! Closed-loop checks of joint-space guidance on the planar 2-link arm.
//!
//! A `Sampler` plays a joint-space `LinearSegment` to a PD tracker with feedforward on the arm's
//! joints. Tracking is measured in joint space and at the end effector, and both the reference
//! and the arm are checked against the joint limits: a move planned within them stays within
//! them, and one that isn't is flagged by exactly how far it goes over.

use nalgebra::{SVector, Vector2};
use orientate::{Guidance, GuidanceError, LinearSegment, Reference, Sampler, Setpoint};
use orientate_examples::arm::TwoLinkArm;
use orientate_examples::metrics::{AxisLimits, LimitMetrics, TrackingMetrics};

/// The time step of every run, in seconds.
const TIME_STEP: f64 = 0.001;

/// The arm's joint limits: shoulder and elbow ranges, speeds and accelerations.
fn joint_limits() -> Result<AxisLimits<f64, 2>, GuidanceError> {
    AxisLimits::new(
        Vector2::new(-2.5, -2.6),
        Vector2::new(2.5, 2.6),
        Vector2::new(2.0, 2.5),
        Vector2::new(6.0, 8.0),
    )
}

/// A 0.4 m upper arm and a 0.3 m forearm, at rest at `joint_angles`.
fn arm_at(joint_angles: Vector2<f64>) -> Result<TwoLinkArm<f64>, GuidanceError> {
    TwoLinkArm::new(0.4, 0.3, joint_angles)
}

/// What one run measured.
#[derive(Debug)]
struct Run {
    /// $\lVert q_d - q \rVert$, in radians.
    joint_tracking: TrackingMetrics<f64>,
    /// $\lVert p(q_d) - p(q) \rVert$, in meters.
    end_effector_tracking: TrackingMetrics<f64>,
    /// The reference against the joint limits.
    reference_limits: LimitMetrics<f64, 2>,
    /// The arm's angles, velocities and commanded accelerations against the joint limits.
    arm_limits: LimitMetrics<f64, 2>,
}

/// Plays `reference` to a PD tracker with feedforward on the arm's joints for `steps` steps.
fn run<R>(reference: R, arm: &mut TwoLinkArm<f64>, steps: u32) -> Result<Run, GuidanceError>
where
    R: Reference<Scalar = f64, Setpoint = Setpoint<SVector<f64, 2>>>,
{
    let (position_gain, velocity_gain) = (25.0, 10.0);
    let mut sampler = Sampler::new(reference);
    let mut run = Run {
        joint_tracking: TrackingMetrics::new(),
        end_effector_tracking: TrackingMetrics::new(),
        reference_limits: LimitMetrics::new(joint_limits()?),
        arm_limits: LimitMetrics::new(joint_limits()?),
    };
    for _ in 0..steps {
        let setpoint = sampler.update(&(), TIME_STEP)?;
        let acceleration = setpoint.acceleration
            + (setpoint.position - arm.joint_angles()) * position_gain
            + (setpoint.velocity - arm.joint_velocities()) * velocity_gain;
        run.joint_tracking.record(&setpoint.position, arm.joint_angles())?;
        let reference_end_effector = arm.forward_kinematics(&setpoint.position)?;
        run.end_effector_tracking
            .record(&reference_end_effector, &arm.end_effector()?)?;
        run.reference_limits.record(&setpoint)?;
        let arm_state = Setpoint::new(*arm.joint_angles(), *arm.joint_velocities(), acceleration);
        run.arm_limits.record(&arm_state)?;
        arm.step(&acceleration, TIME_STEP)?;
    }
    // The state after the last step, so a breach on the final step is counted too. No command
    // follows it, so its acceleration is zero.
    let final_state = Setpoint::new(*arm.joint_angles(), *arm.joint_velocities(), Vector2::zeros());
    run.arm_limits.record(&final_state)?;
    Ok(run)
}

#[test]
fn a_trapezoid_planned_within_the_joint_limits_stays_within_them() {
    let home = Vector2::<f64>::new(-0.5, 1.0);
    let target = Vector2::new(1.2, -0.8);
    // Planning below the joint limits leaves the tracker room to correct.
    let planning_velocity = Vector2::new(1.5, 2.0);
    let planning_acceleration = Vector2::new(4.0, 6.0);
    let segment = LinearSegment::trapezoidal(home, target, planning_velocity, planning_acceleration).unwrap();
    // The shoulder moves 1.7 rad at up to 1.5 rad/s and sets the duration, 1.7 / 1.5 + 1.5 / 4.
    assert!((segment.duration() - (1.7 / 1.5 + 1.5 / 4.0)).abs() < 1e-12);
    // 1.5 s of motion, then 2.5 s to settle on the target.
    let mut arm = arm_at(home).unwrap();
    let run = run(segment, &mut arm, 4000).unwrap();

    assert_eq!(run.reference_limits.violations(), 0, "{run:?}");
    assert_eq!(run.arm_limits.violations(), 0, "{run:?}");
    // The trapezoid's acceleration steps, followed a step late by the arm, set the error: well
    // under a milliradian at the joints, a fraction of a millimeter at the end effector.
    assert!(run.joint_tracking.max_error().unwrap() < 5e-4, "{run:?}");
    assert!(run.end_effector_tracking.max_error().unwrap() < 3.5e-4, "{run:?}");
    let goal = arm.forward_kinematics(&target).unwrap();
    assert!((arm.end_effector().unwrap() - goal).norm() < 1e-6, "{run:?}");
}

#[test]
fn a_minimum_jerk_move_too_fast_for_the_joints_is_flagged_by_its_analytic_peaks() {
    let home = Vector2::<f64>::new(0.0, 0.0);
    let displacement = Vector2::new(1.2, 1.3);
    let duration = 0.5;
    let segment = LinearSegment::minimum_jerk(home, home + displacement, duration).unwrap();
    let mut arm = arm_at(home).unwrap();
    let run = run(segment, &mut arm, 1000).unwrap();

    // Minimum jerk peaks at 15/8 |Δq| / T in speed, at t = T/2 (on the sample grid), and at
    // 10√3/3 |Δq| / T² in acceleration. The worst excess is the larger of the two joints'.
    let limits = joint_limits().unwrap();
    let max_velocity = limits.max_velocity();
    let max_acceleration = limits.max_acceleration();
    let peak_velocity = displacement * (15.0 / 8.0 / duration);
    let peak_acceleration = displacement * (10.0 * 3.0_f64.sqrt() / 3.0 / (duration * duration));
    let velocity_excess = (peak_velocity - max_velocity).max();
    let acceleration_excess = (peak_acceleration - max_acceleration).max();
    assert!((velocity_excess - 2.5).abs() < 1e-12); // the shoulder, at 4.5 rad/s
    assert!((acceleration_excess - 22.022_213_997_860_54).abs() < 1e-9); // the elbow
    let reference = run.reference_limits;
    assert!(
        (reference.worst_velocity_excess() - velocity_excess).abs() < 1e-9,
        "{run:?}"
    );
    // The acceleration peak falls 0.34 ms from the nearest sample, which reads low by about
    // snap * Δt² / 2 = 2.5e-4 rad/s².
    assert!(
        (reference.worst_acceleration_excess() - acceleration_excess).abs() < 5e-4,
        "{run:?}"
    );
    assert_eq!(reference.worst_position_excess(), 0.0);
    assert!(reference.violations() > 0 && reference.violations() < reference.samples());
    // The kinematic arm follows it anyway, so it breaks the same limits.
    assert!(run.arm_limits.worst_velocity_excess() > 2.0, "{run:?}");
}

#[test]
fn a_target_beyond_a_joint_range_is_flagged_by_how_far() {
    let home = Vector2::<f64>::new(0.0, 2.0);
    let beyond = Vector2::new(0.0, 2.8);
    let segment = LinearSegment::trapezoidal(home, beyond, Vector2::new(1.0, 1.0), Vector2::new(2.0, 2.0)).unwrap();
    // 1.3 s of motion, then 2.7 s to settle on the target.
    let mut arm = arm_at(home).unwrap();
    let run = run(segment, &mut arm, 4000).unwrap();
    let reference = run.reference_limits;
    // The elbow's range ends at 2.6 rad; the reference holds 2.8 once there.
    assert!((reference.worst_position_excess() - 0.2).abs() < 1e-12, "{run:?}");
    assert_eq!(reference.worst_velocity_excess(), 0.0);
    assert_eq!(reference.worst_acceleration_excess(), 0.0);
    assert!((run.arm_limits.worst_position_excess() - 0.2).abs() < 1e-6, "{run:?}");
}
