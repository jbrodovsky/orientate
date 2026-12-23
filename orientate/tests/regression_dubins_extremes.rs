//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/82>.

use nalgebra::Vector2;
use orientate::GuidanceError;
use orientate::vehicle::dubins::{DubinsPath, Pose2};
use orientate::vehicle::path::Path;

const fn east(x: f32) -> Pose2<f32> {
    Pose2::new(Vector2::new(x, 0.0), 0.0)
}

#[test]
fn a_path_with_an_unrepresentable_arc_center_is_rejected() {
    let pose = Pose2::new(Vector2::new(0.0, 1.5e308_f64), 0.0);
    assert_eq!(DubinsPath::shortest(pose, pose, 0.5e308), Err(GuidanceError::NonFinite));
}

#[test]
fn tiny_problems_do_not_underflow() {
    let path = DubinsPath::shortest(east(0.0), east(1e-25), 1e-25).unwrap();
    assert!((path.length() / 1e-25 - 1.0).abs() < 1e-5, "{}", path.length());
}

#[test]
fn large_problems_do_not_overflow() {
    for (goal, radius) in [(1e20_f32, 1e20_f32), (1000.0, 1e-17)] {
        let path = DubinsPath::shortest(east(0.0), east(goal), radius).unwrap();
        assert!((path.length() / goal - 1.0).abs() < 1e-5, "{}", path.length());
    }
}

#[test]
fn a_far_query_projects_onto_the_path() {
    let start = Pose2::new(Vector2::zeros(), 0.0_f64);
    let goal = Pose2::new(Vector2::new(50.0, 0.0), 0.0);
    let path = DubinsPath::shortest(start, goal, 10.0).unwrap();
    let point = path.project(&Vector2::new(1e200, 0.0)).unwrap();
    assert!((point.point() - goal.position).norm() < 1e-9);
}
