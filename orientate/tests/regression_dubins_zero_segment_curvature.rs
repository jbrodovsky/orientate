//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/99>.

use core::f64::consts::PI;
use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::dubins::{DubinsPath, DubinsWord, Pose2};
use orientate::vehicle::path::{LineOfSight, Path, PathState, PurePursuit};

#[test]
fn straight_dubins_path_has_zero_curvature_at_endpoints_and_projections() {
    let start = Pose2::new(Vector2::zeros(), 0.0_f64);
    let goal = Pose2::new(Vector2::new(100.0, 0.0), 0.0);
    let path = DubinsPath::shortest(start, goal, 20.0).unwrap();

    for query in [
        Vector2::new(100.0, 5.0),
        Vector2::new(105.0, 0.0),
        Vector2::new(0.0, 5.0),
    ] {
        let projected = path.project(&query).unwrap();
        assert_eq!(projected.curvature(), 0.0, "query {query:?}");
    }

    for arc_length in [0.0, -1.0, 100.0, 120.0] {
        let (_, curvature) = path.sample(arc_length).unwrap();
        assert_eq!(curvature, 0.0, "arc_length {arc_length}");
    }
}

#[test]
fn single_arc_paths_keep_true_curvature_at_end() {
    let radius = 20.0_f64;
    let start = Pose2::new(Vector2::zeros(), 0.0);

    let psn = DubinsPath::with_word(
        start,
        Pose2::new(Vector2::new(0.0, 40.0), PI),
        radius,
        DubinsWord::PositiveStraightNegative,
    )
    .unwrap()
    .unwrap();
    let psn_lengths = psn.segment_lengths();
    assert!(psn_lengths[0] > 0.0);
    assert_eq!(psn_lengths[1], 0.0);
    assert_eq!(psn_lengths[2], 0.0);
    assert!((psn.project(&Vector2::new(0.0, 45.0)).unwrap().curvature() - 1.0 / radius).abs() < 1e-12);
    assert!((psn.sample(psn.length()).unwrap().1 - 1.0 / radius).abs() < 1e-12);

    let nsp = DubinsPath::with_word(
        start,
        Pose2::new(Vector2::new(0.0, -40.0), -PI),
        radius,
        DubinsWord::NegativeStraightPositive,
    )
    .unwrap()
    .unwrap();
    let nsp_lengths = nsp.segment_lengths();
    assert!(nsp_lengths[0] > 0.0);
    assert_eq!(nsp_lengths[1], 0.0);
    assert_eq!(nsp_lengths[2], 0.0);
    assert!((nsp.project(&Vector2::new(0.0, -45.0)).unwrap().curvature() + 1.0 / radius).abs() < 1e-12);
    assert!((nsp.sample(nsp.length()).unwrap().1 + 1.0 / radius).abs() < 1e-12);
}

#[test]
fn pure_final_turn_reads_curvature_from_active_last_segment_at_zero() {
    let radius = 20.0_f64;
    let path = DubinsPath::with_word(
        Pose2::new(Vector2::zeros(), 0.0),
        Pose2::new(Vector2::new(0.0, 40.0), PI),
        radius,
        DubinsWord::NegativeStraightPositive,
    )
    .unwrap()
    .unwrap();
    let lengths = path.segment_lengths();
    assert_eq!(lengths[0], 0.0);
    assert_eq!(lengths[1], 0.0);
    assert!(lengths[2] > 0.0);

    let (_, curvature) = path.sample(0.0).unwrap();
    assert!((curvature - 1.0 / radius).abs() < 1e-12, "curvature {curvature}");
}

#[test]
fn zero_length_path_has_zero_curvature() {
    let pose = Pose2::new(Vector2::new(10.0, -5.0), 0.7_f64);
    let path = DubinsPath::shortest(pose, pose, 15.0).unwrap();
    assert_eq!(path.length(), 0.0);
    assert_eq!(path.project(&Vector2::new(12.0, -3.0)).unwrap().curvature(), 0.0);
    assert_eq!(path.sample(0.0).unwrap().1, 0.0);
}

#[test]
fn path_followers_see_zero_curvature_past_end_of_straight_dubins_path() {
    let start = Pose2::new(Vector2::zeros(), 0.0_f64);
    let goal = Pose2::new(Vector2::new(100.0, 0.0), 0.0);
    let path = DubinsPath::shortest(start, goal, 20.0).unwrap();

    let vehicle = VehicleState::new(Vector2::new(100.0, 5.0), Vector2::new(10.0, 0.0));
    let state = PathState::new(&vehicle, &path).unwrap();
    assert_eq!(state.path_course_rate(), 0.0);

    let mut los = LineOfSight::new(20.0).unwrap();
    assert_eq!(los.update(&state, 0.1).unwrap().course_rate, 0.0);

    let goal_point = PurePursuit::new(10.0).unwrap().goal_point(&state).unwrap();
    assert_eq!(goal_point.y, 0.0);
}
