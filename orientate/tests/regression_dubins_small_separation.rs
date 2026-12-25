//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/100>.

use nalgebra::Vector2;
use orientate::vehicle::dubins::{DubinsPath, DubinsWord, Pose2};

#[test]
fn small_nonzero_separation_f32_returns_csc_path_not_zero_length() {
    let radius = 100.0_f32;
    let start = Pose2::new(Vector2::zeros(), 0.0);
    for ratio in [4e-4_f32, 2e-4, 1e-5] {
        let separation = ratio * radius;
        let goal = Pose2::new(Vector2::new(separation, 0.0), 0.0);
        let path = DubinsPath::shortest(start, goal, radius).unwrap();
        assert!(
            matches!(
                path.word(),
                DubinsWord::PositiveStraightPositive | DubinsWord::NegativeStraightNegative
            ),
            "ratio {ratio}: unexpected word {:?}",
            path.word()
        );
        assert!(
            (path.length() / separation - 1.0).abs() < 1e-5,
            "ratio {ratio}: length {} != {separation}",
            path.length()
        );
        let (mid, _) = path.sample(0.5 * path.length()).unwrap();
        assert!(
            (mid.position - Vector2::new(0.5 * separation, 0.0)).norm() < 1e-5 * separation,
            "ratio {ratio}: mid {:?} misses expected ({}, 0.0)",
            mid.position,
            0.5 * separation
        );
        let (near_end, _) = path.sample(path.length() * (1.0 - 1e-4)).unwrap();
        assert!(
            (near_end.position - goal.position).norm() < 2e-4 * separation,
            "ratio {ratio}: near_end {:?} misses {:?}",
            near_end.position,
            goal.position
        );
    }
}

#[test]
fn small_nonzero_separation_f64_returns_csc_path_not_zero_length() {
    let radius = 100.0_f64;
    let start = Pose2::new(Vector2::zeros(), 0.0);
    for ratio in [2e-8_f64, 1e-8, 1e-12] {
        let separation = ratio * radius;
        let goal = Pose2::new(Vector2::new(separation, 0.0), 0.0);
        let path = DubinsPath::shortest(start, goal, radius).unwrap();
        assert!(
            matches!(
                path.word(),
                DubinsWord::PositiveStraightPositive | DubinsWord::NegativeStraightNegative
            ),
            "ratio {ratio}: unexpected word {:?}",
            path.word()
        );
        assert!(
            (path.length() / separation - 1.0).abs() < 1e-12,
            "ratio {ratio}: length {} != {separation}",
            path.length()
        );
        let (mid, _) = path.sample(0.5 * path.length()).unwrap();
        assert!(
            (mid.position - Vector2::new(0.5 * separation, 0.0)).norm() < 1e-12 * separation,
            "ratio {ratio}: mid {:?}",
            mid.position
        );
    }
}

#[test]
fn small_separation_with_non_aligned_headings_matches_best_candidate_and_reaches_goal() {
    let radius_f32 = 50.0_f32;
    for (separation, start_course, goal_course) in [
        (1e-4_f32 * radius_f32, 1e-5_f32, -1e-5_f32),
        (1e-5_f32 * radius_f32, 0.2_f32, 0.2_f32 + 1e-6_f32),
    ] {
        let start = Pose2::new(Vector2::zeros(), start_course);
        let goal = Pose2::new(Vector2::new(separation, 0.0), goal_course);
        let shortest = DubinsPath::shortest(start, goal, radius_f32).unwrap();
        assert!(
            shortest.length() >= separation * (1.0 - 1e-5),
            "shortest {} < separation {separation} ({:?})",
            shortest.length(),
            shortest.word()
        );

        let mut best_length = f32::INFINITY;
        for word in DubinsWord::ALL {
            let Some(candidate) = DubinsPath::with_word(start, goal, radius_f32, word).unwrap() else {
                continue;
            };
            assert!(
                candidate.length() >= separation * (1.0 - 1e-5),
                "{word:?} length {} < separation {separation}",
                candidate.length()
            );
            best_length = best_length.min(candidate.length());
            let step = (candidate.length() * 1e-4).max(1e-4 * separation);
            let sample_at = (candidate.length() - step).max(0.0);
            let (near_end, _) = candidate.sample(sample_at).unwrap();
            let miss = (near_end.position - goal.position).norm();
            assert!(
                miss <= 2.0 * step + 1e-3 * separation,
                "{word:?} misses goal by {miss} (len={})",
                candidate.length()
            );
        }
        assert!(
            (shortest.length() - best_length).abs() <= 1e-4 * separation,
            "shortest {} != best {best_length}",
            shortest.length()
        );
    }

    let radius_f64 = 50.0_f64;
    for (separation, start_course, goal_course) in [
        (1e-8_f64 * radius_f64, 1e-9_f64, -1e-9_f64),
        (1e-12_f64 * radius_f64, 0.2_f64, 0.2_f64 + 1e-12_f64),
    ] {
        let start = Pose2::new(Vector2::zeros(), start_course);
        let goal = Pose2::new(Vector2::new(separation, 0.0), goal_course);
        let shortest = DubinsPath::shortest(start, goal, radius_f64).unwrap();
        assert!(
            shortest.length() >= separation * (1.0 - 1e-12),
            "shortest {} < separation {separation} ({:?})",
            shortest.length(),
            shortest.word()
        );

        let mut best_length = f64::INFINITY;
        for word in DubinsWord::ALL {
            let Some(candidate) = DubinsPath::with_word(start, goal, radius_f64, word).unwrap() else {
                continue;
            };
            assert!(
                candidate.length() >= separation * (1.0 - 1e-12),
                "{word:?} length {} < separation {separation}",
                candidate.length()
            );
            best_length = best_length.min(candidate.length());
            let step = (candidate.length() * 1e-9).max(1e-9 * separation);
            let sample_at = (candidate.length() - step).max(0.0);
            let (near_end, _) = candidate.sample(sample_at).unwrap();
            let miss = (near_end.position - goal.position).norm();
            assert!(
                miss <= 2.0 * step + 1e-6 * separation,
                "{word:?} misses goal by {miss} (len={})",
                candidate.length()
            );
        }
        assert!(
            (shortest.length() - best_length).abs() <= 1e-9 * separation,
            "shortest {} != best {best_length}",
            shortest.length()
        );
    }
}
