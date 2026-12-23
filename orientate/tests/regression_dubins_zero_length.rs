//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/76>.

use nalgebra::Vector2;
use orientate::vehicle::dubins::{DubinsPath, DubinsWord, Pose2};

#[test]
fn identical_poses_give_a_zero_length_path_at_every_heading() {
    let position = Vector2::new(3.0_f64, -4.0);
    for index in -1000..=1000 {
        let pose = Pose2::new(position, f64::from(index) * 0.00314);
        let shortest = DubinsPath::shortest(pose, pose, 10.0).unwrap();
        assert!(shortest.length() < 1e-9, "heading {index}: {}", shortest.length());
        for word in DubinsWord::ALL {
            let Some(path) = DubinsPath::with_word(pose, pose, 10.0, word).unwrap() else {
                continue;
            };
            assert!(path.length() < 1e-9, "heading {index} {word:?}: {}", path.length());
        }
    }
}

#[test]
fn identical_poses_give_a_zero_length_path_in_f32() {
    for index in -1000_i16..=1000 {
        let pose = Pose2::new(Vector2::new(3.0_f32, -4.0), f32::from(index) * 0.00314);
        let shortest = DubinsPath::shortest(pose, pose, 10.0).unwrap();
        assert!(shortest.length() < 1e-3, "heading {index}: {}", shortest.length());
    }
}

#[test]
fn a_straight_line_has_no_spurious_loop() {
    let start = Pose2::new(Vector2::zeros(), 1e-20_f64);
    let goal = Pose2::new(Vector2::new(100.0, 0.0), 1e-20_f64);
    for word in [
        DubinsWord::PositiveStraightPositive,
        DubinsWord::NegativeStraightNegative,
    ] {
        let path = DubinsPath::with_word(start, goal, 10.0, word).unwrap().unwrap();
        assert!((path.length() - 100.0).abs() < 1e-9, "{word:?}: {}", path.length());
    }
}

#[test]
fn a_long_path_with_a_slight_offset_still_reaches_its_goal() {
    let start = Pose2::new(Vector2::zeros(), 0.0_f32);
    let goal = Pose2::new(Vector2::new(1e6_f32, -5.0), 0.0);
    let path = DubinsPath::shortest(start, goal, 10.0).unwrap();
    // Sampled 1 m short, because the last sample is the goal itself whatever the segments do.
    let (near_end, _) = path.sample(path.length() - 1.0).unwrap();
    let miss = (near_end.position - goal.position).norm();
    assert!(miss < 2.0, "{:?} misses by {miss}", path.word());
}
