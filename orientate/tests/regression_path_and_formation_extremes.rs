//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/84>.

use nalgebra::Vector2;
use orientate::vehicle::formation::{FormationOffset, FormationState, LeaderFollower, LeaderState};
use orientate::vehicle::path::{CourseRateLimiter, CourseSetpoint, IntegralLineOfSight, Line, PathState, PurePursuit};
use orientate::vehicle::{VehicleState, wrap_angle};
use orientate::{Guidance, GuidanceError};

fn on_east_line(vehicle: &VehicleState<f64, 2>) -> Result<PathState<f64>, GuidanceError> {
    PathState::new(vehicle, &Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0))?)
}

#[test]
fn a_huge_raw_course_is_not_biased_by_the_last_course() {
    let mut limiter = CourseRateLimiter::new(1.0_f64).unwrap();
    limiter.update(&CourseSetpoint::new(0.5, 0.0), 0.1).unwrap();
    let output = limiter.update(&CourseSetpoint::new(1e16, 0.0), 10.0).unwrap();
    assert!(wrap_angle(output.course - wrap_angle(1e16)).abs() < 1e-12);
}

#[test]
fn integral_line_of_sight_accepts_a_stationary_vehicle_far_from_the_path() {
    let vehicle = VehicleState::new(Vector2::new(0.0, 1e300), Vector2::zeros());
    let state = on_east_line(&vehicle).unwrap();
    let mut law = IntegralLineOfSight::new(1e-100, 1.0).unwrap();
    let setpoint = law.update(&state, 0.1).unwrap();
    assert!((setpoint.course + core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!(setpoint.course_rate.abs() < 1e-12);
    assert!(law.cross_track_integral().abs() < 1e-12);
}

#[test]
fn pure_pursuit_does_not_overflow_the_speed() {
    let vehicle = VehicleState::new(Vector2::new(0.0, 1e300), Vector2::new(0.0, 1e300));
    let state = on_east_line(&vehicle).unwrap();
    let mut law = PurePursuit::new(1e300).unwrap();
    let setpoint = law.update(&state, 0.1).unwrap();
    assert!((setpoint.course_rate.abs() - 2.0).abs() < 1e-12);
}

#[test]
fn a_zero_offset_follower_accepts_a_huge_turn_rate() {
    let leader_motion = VehicleState::new(Vector2::zeros(), Vector2::new(10.0, 0.0));
    let leader = LeaderState::new(leader_motion, 0.0, 1e200);
    let mut law = LeaderFollower::new(FormationOffset::new(0.0, 0.0), 1.0).unwrap();
    let follower = VehicleState::new(Vector2::zeros(), Vector2::zeros());
    assert!(law.update(&FormationState::new(follower, leader), 0.1).is_ok());
}
