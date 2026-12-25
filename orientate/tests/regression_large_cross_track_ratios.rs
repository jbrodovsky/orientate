//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/96>.

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset, FormationState, LeaderState};
use orientate::vehicle::path::{IntegralLineOfSight, Line, LineOfSight, PathState, VectorField};

#[test]
fn line_of_sight_handles_large_cross_track_ratios() {
    let line_f32 = Line::new(Vector2::zeros(), Vector2::new(1.0_f32, 0.0)).unwrap();
    let vehicle_f32 = VehicleState::new(Vector2::new(0.0_f32, 1.0), Vector2::new(0.0, 1e20));
    let state_f32 = PathState::new(&vehicle_f32, &line_f32).unwrap();
    let mut los_f32 = LineOfSight::new(1e-20_f32).unwrap();
    let setpoint_f32 = los_f32.update(&state_f32, 0.1).unwrap();
    assert!(
        (setpoint_f32.course_rate + 1.0).abs() < 1e-6,
        "f32 rate: {}",
        setpoint_f32.course_rate
    );

    let line_f64 = Line::new(Vector2::zeros(), Vector2::new(1.0_f64, 0.0)).unwrap();
    let vehicle_f64 = VehicleState::new(Vector2::new(0.0_f64, 1.0), Vector2::new(0.0, 1e120));
    let state_f64 = PathState::new(&vehicle_f64, &line_f64).unwrap();
    let mut los_f64 = LineOfSight::new(1e-200_f64).unwrap();
    let setpoint_f64 = los_f64.update(&state_f64, 0.1).unwrap();
    assert!(
        (setpoint_f64.course_rate + 1e-80).abs() < 1e-92,
        "f64 rate: {}",
        setpoint_f64.course_rate
    );
}

#[test]
fn vector_field_handles_large_scaled_errors_and_product_overflow() {
    let line_f32 = Line::new(Vector2::zeros(), Vector2::new(1.0_f32, 0.0)).unwrap();
    let vehicle_f32 = VehicleState::new(Vector2::new(0.0_f32, 1.0), Vector2::new(0.0, 1e20));
    let state_f32 = PathState::new(&vehicle_f32, &line_f32).unwrap();
    let mut vf_f32 = VectorField::new(core::f32::consts::FRAC_PI_2, 1e20_f32).unwrap();
    let setpoint_f32 = vf_f32.update(&state_f32, 0.1).unwrap();
    assert!(
        (setpoint_f32.course_rate + 1.0).abs() < 1e-6,
        "f32 rate: {}",
        setpoint_f32.course_rate
    );

    let line_f64 = Line::new(Vector2::zeros(), Vector2::new(1.0_f64, 0.0)).unwrap();
    let vehicle_f64 = VehicleState::new(Vector2::new(0.0_f64, 1.0), Vector2::new(0.0, 1e120));
    let state_f64 = PathState::new(&vehicle_f64, &line_f64).unwrap();
    let mut vf_f64 = VectorField::new(core::f64::consts::FRAC_PI_2, 1e200_f64).unwrap();
    let setpoint_f64 = vf_f64.update(&state_f64, 0.1).unwrap();
    assert!(
        (setpoint_f64.course_rate + 1e-80).abs() < 1e-92,
        "f64 rate: {}",
        setpoint_f64.course_rate
    );

    // k * e overflows to infinity (!s.is_finite()), while e_dot / (k * e^2) is finite.
    let overflow_vehicle = VehicleState::new(Vector2::new(0.0_f64, 1e20), Vector2::new(0.0, 1e308));
    let overflow_state = PathState::new(&overflow_vehicle, &line_f64).unwrap();
    let mut vf_overflow = VectorField::new(core::f64::consts::FRAC_PI_2, 1e308_f64).unwrap();
    let overflow_setpoint = vf_overflow.update(&overflow_state, 0.1).unwrap();
    assert!(
        (overflow_setpoint.course_rate + 1e-40).abs() < 1e-52,
        "overflow rate: {}",
        overflow_setpoint.course_rate
    );
}

#[test]
fn integral_line_of_sight_handles_large_cross_track_ratios() {
    let line = Line::new(Vector2::zeros(), Vector2::new(1.0_f32, 0.0)).unwrap();
    let vehicle = VehicleState::new(Vector2::new(0.0_f32, 1.0), Vector2::new(0.0, 1e20));
    let state = PathState::new(&vehicle, &line).unwrap();
    let mut ilos = IntegralLineOfSight::new(1e-20_f32, 1.0).unwrap();
    let setpoint = ilos.update(&state, 0.1).unwrap();
    assert!(
        (setpoint.course_rate + 1.0).abs() < 1e-6,
        "ilos rate: {}",
        setpoint.course_rate
    );
}

#[test]
fn course_leader_follower_handles_large_cross_track_ratios_when_moving() {
    let leader_motion = VehicleState::new(Vector2::zeros(), Vector2::new(1.0_f32, 0.0));
    let leader = LeaderState::new(leader_motion, 0.0, 0.0);
    let follower = VehicleState::new(Vector2::new(0.0_f32, 1.0), Vector2::new(0.0, 1e20));
    let mut law = CourseLeaderFollower::new(FormationOffset::new(0.0, 0.0), 1e-20_f32).unwrap();
    let setpoint = law.update(&FormationState::new(follower, leader), 0.1).unwrap();
    assert!(
        (setpoint.course_rate + 1.0).abs() < 1e-6,
        "formation rate: {}",
        setpoint.course_rate
    );
}

#[test]
fn course_leader_follower_handles_extreme_stationary_positions() {
    let leader_motion = VehicleState::new(Vector2::new(1e308_f64, 1e307), Vector2::zeros());
    let leader = LeaderState::new(leader_motion, 0.0, 0.0);
    let follower = VehicleState::new(Vector2::new(-1e308_f64, 0.0), Vector2::zeros());
    let mut law = CourseLeaderFollower::new(FormationOffset::new(0.0, 0.0), 10.0).unwrap();
    let setpoint = law.update(&FormationState::new(follower, leader), 0.1).unwrap();
    let expected_course = 1.0_f64.atan2(20.0);
    assert!(
        (setpoint.course - expected_course).abs() < 1e-12,
        "course {} != {expected_course}",
        setpoint.course
    );
    assert_eq!(setpoint.course_rate, 0.0);
}
