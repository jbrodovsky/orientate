//! Regression test for <https://github.com/jbrodovsky/orientate/issues/78>.

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset, FormationState, LeaderState};
use orientate::vehicle::{VehicleState, wrap_angle};

/// A leader on a 20 m circle, and a follower 50 m behind its slot flying straight on.
fn state_at(time: f64) -> FormationState<f64> {
    let (turn_rate, speed) = (0.5, 10.0);
    let radius = speed / turn_rate;
    let heading: f64 = turn_rate * time;
    let leader = VehicleState::new(
        Vector2::new(radius * heading.sin(), radius * (1.0 - heading.cos())),
        Vector2::new(speed * heading.cos(), speed * heading.sin()),
    );
    let velocity = Vector2::new(10.0, 0.0);
    let follower = VehicleState::new(Vector2::new(-60.0, 0.0) + velocity * time, velocity);
    FormationState::new(follower, LeaderState::new(leader, heading, turn_rate))
}

#[test]
fn course_rate_is_the_derivative_of_the_commanded_course() {
    let mut law = CourseLeaderFollower::new(FormationOffset::new(-10.0, 0.0), 20.0).unwrap();
    let step = 1e-6;
    for time in [0.0, 0.3, 1.0, 2.5] {
        let before = law.update(&state_at(time - step), 0.01).unwrap();
        let now = law.update(&state_at(time), 0.01).unwrap();
        let after = law.update(&state_at(time + step), 0.01).unwrap();
        let numerical = wrap_angle(after.course - before.course) / (2.0 * step);
        assert!(
            (now.course_rate - numerical).abs() < 1e-4,
            "at {time}: {} != {numerical}",
            now.course_rate
        );
    }
}
