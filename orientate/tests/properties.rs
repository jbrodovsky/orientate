//! Property tests for the core contracts: every accepted value is finite and in range, every
//! rejected call leaves state unchanged, and fixed-capacity storage never overflows.

mod common;

use common::{
    any_scalar, any_vector, call_checking_unchanged_on_err, finite_scalar, finite_vector, is_finite, positive_scalar,
    positive_vector,
};
use core::f64::consts::{FRAC_PI_2, PI, TAU};
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::manifold::so3::{Left, Perturbation, Right, So3};
use nalgebra::{Quaternion, SVector, UnitQuaternion, Vector1, Vector2};
use orientate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal};
use orientate::vehicle::dubins::{DubinsPath, DubinsWord, Pose2};
use orientate::vehicle::formation::{
    CourseLeaderFollower, FormationOffset, FormationState, LeaderFollower, LeaderState,
};
use orientate::vehicle::path::{
    CourseRateLimiter, CourseSetpoint, IntegralLineOfSight, Line, LineOfSight, Loiter, LoiterLimit, Orbit, Path,
    PathPoint, PathState, PurePursuit, VectorField,
};
use orientate::vehicle::pronav::{
    AugmentationBase, AugmentedProportionalNavigation, Engagement, PureProportionalNavigation, TerminalAngleGuidance,
    TrueProportionalNavigation,
};
use orientate::vehicle::{Turn, VehicleState};
use orientate::{
    Guidance, GuidanceError, Interpolation, LinearSegment, Mission, Progress, Reference, Sampler, Sequencer, Setpoint,
    SwitchingRule, Trajectory, TrajectoryPoint, ViaPoints, Waypoint,
};
use proptest::prelude::*;

/// Orientations from every direction in $\mathbb{R}^4$ away from the origin, normalized, so both
/// signs of each rotation occur.
fn any_orientation<P: Perturbation>() -> impl Strategy<Value = So3<f64, P>> {
    proptest::array::uniform4(-1.0..1.0_f64)
        .prop_filter("away from the origin", |coords| {
            coords.iter().map(|coord| coord * coord).sum::<f64>() > 1e-6
        })
        .prop_map(|[w, i, j, k]| {
            So3::from_unit_quaternion(UnitQuaternion::from_quaternion(Quaternion::new(w, i, j, k)))
        })
}

/// Quaternions as they might arrive from outside: unit ones, ones off unit length (zero,
/// subnormal, huge), and ones with non-finite coordinates, wrapped without normalizing.
fn any_quaternion<P: Perturbation>() -> impl Strategy<Value = So3<f64, P>> {
    prop_oneof![
        3 => any_orientation::<P>(),
        1 => proptest::array::uniform4(any_scalar())
            .prop_map(|[w, i, j, k]| So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(w, i, j, k)))),
        1 => (any_orientation::<P>(), prop_oneof![Just(0.0), Just(5e-324), Just(1.0 + 1e-6), Just(1e300)])
            .prop_map(|(orientation, scale)| {
                So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::from_vector(
                    orientation.unit_quaternion().coords.scale(scale),
                )))
            }),
    ]
}

/// Whether a rotation's quaternion is finite and unit length to within the crate's tolerance,
/// $\left| \lVert q \rVert - 1 \right| \le \sqrt{\epsilon}$.
fn is_rotation<P: Perturbation>(orientation: &So3<f64, P>) -> bool {
    let coords = &orientation.unit_quaternion().coords;
    coords.iter().all(|coord| coord.is_finite()) && (coords.norm() - 1.0).abs() <= f64::EPSILON.sqrt()
}

/// Rotations from the identity to a half turn, including subnormal and zero angles.
fn any_rotation_vector() -> impl Strategy<Value = nalgebra::Vector3<f64>> {
    (
        proptest::array::uniform3(-1.0..1.0_f64).prop_filter("a direction", |axis| {
            axis.iter().map(|coord| coord * coord).sum::<f64>() > 1e-6
        }),
        prop_oneof![3 => 0.0..PI, 1 => Just(0.0), 1 => Just(5e-324), 1 => Just(1e-300), 1 => Just(PI)],
    )
        .prop_map(|(axis, angle)| nalgebra::Vector3::from(axis).normalize() * angle)
}

/// Relative slack for limits, which hold to within rounding.
const LIMIT_TOLERANCE: f64 = 1e-9;

/// Checks a built time scaling: a finite duration $T > 0$, finite peaks, and finite samples
/// within those peaks at `time` and at `fraction` of the way through, or `NonFinite` for a
/// non-finite time.
fn check_time_scaling(scaling: &impl TimeScaling<Scalar = f64>, time: f64, fraction: f64) -> Result<(), TestCaseError> {
    let duration = scaling.duration();
    prop_assert!(duration.is_finite() && duration > 0.0);
    let (peak_rate, peak_acceleration) = (scaling.peak_rate(), scaling.peak_acceleration());
    prop_assert!(peak_rate.is_finite() && peak_rate >= 0.0);
    prop_assert!(peak_acceleration.is_finite() && peak_acceleration >= 0.0);
    for time in [time, duration * fraction] {
        match scaling.sample(time) {
            Ok(sample) => {
                prop_assert!(sample.value.is_finite() && sample.rate.is_finite() && sample.acceleration.is_finite());
                // Subnormal peaks carry an absolute rounding error of a few smallest subnormals.
                prop_assert!(sample.rate.abs() <= peak_rate * (1.0 + LIMIT_TOLERANCE) + 1e-320);
                prop_assert!(sample.acceleration.abs() <= peak_acceleration * (1.0 + LIMIT_TOLERANCE) + 1e-320);
            }
            Err(error) => prop_assert!(error == GuidanceError::NonFinite && !time.is_finite()),
        }
    }
    Ok(())
}

/// Checks a built segment: exact boundaries, and finite samples at `time` and at `fraction` of
/// the way through, within the per-axis limits if any were given.
fn check_segment<S: TimeScaling<Scalar = f64>>(
    segment: &LinearSegment<SVector<f64, 3>, S>,
    limits: Option<(&SVector<f64, 3>, &SVector<f64, 3>)>,
    time: f64,
    fraction: f64,
) -> Result<(), TestCaseError> {
    let duration = segment.duration();
    prop_assert!(duration.is_finite() && duration > 0.0);
    prop_assert_eq!(segment.sample(0.0), Ok(Setpoint::hold(*segment.start())));
    prop_assert_eq!(segment.sample(duration), Ok(Setpoint::hold(*segment.goal())));
    for time in [time, duration * fraction] {
        let Ok(setpoint) = segment.sample(time) else {
            prop_assert!(!time.is_finite());
            continue;
        };
        prop_assert!(setpoint.is_finite());
        if let Some((max_velocity, max_acceleration)) = limits {
            let distance = (segment.goal() - segment.start()).abs();
            // A per-axis limit over a long move can make the path-parameter limit subnormal,
            // which rounds with an absolute error of a few smallest subnormals per meter.
            let slack = distance * 1e-320;
            let velocity_bound = max_velocity * (1.0 + LIMIT_TOLERANCE) + slack;
            let acceleration_bound = max_acceleration * (1.0 + LIMIT_TOLERANCE) + slack;
            prop_assert!(setpoint.velocity.abs() <= velocity_bound, "{setpoint:?}");
            prop_assert!(setpoint.acceleration.abs() <= acceleration_bound, "{setpoint:?}");
        }
    }
    Ok(())
}

/// Whether the switching rule counts `configuration` as reaching `waypoint` on the leg from
/// `start`, computed apart from the sequencer with plain norms and dot products.
///
/// # Returns
///
/// `Some` when the answer is clear by a relative margin of $10^{-9}$, and `None` within rounding
/// of a boundary or where a norm overflows.
fn reached_by_rule(
    configuration: &SVector<f64, 3>,
    start: &SVector<f64, 3>,
    waypoint: &Waypoint<SVector<f64, 3>>,
    leg_plane: bool,
) -> Option<bool> {
    let margin = 1e-9;
    let offset = configuration - waypoint.configuration();
    let distance = offset.norm();
    let radius = waypoint.acceptance_radius();
    if !distance.is_finite() {
        return None;
    }
    let inside = if distance <= radius * (1.0 - margin) {
        Some(true)
    } else if distance > radius * (1.0 + margin) {
        Some(false)
    } else {
        None
    };
    let leg = waypoint.configuration() - start;
    if !leg_plane || inside == Some(true) || leg == SVector::<f64, 3>::zeros() {
        return inside;
    }
    let alignment = offset.dot(&leg);
    let tolerance = margin * distance * leg.norm();
    if alignment > tolerance {
        Some(true)
    } else if alignment < -tolerance {
        inside
    } else {
        inside.filter(|&inside| inside)
    }
}

/// How many waypoints a sequencer has reached, and how many it has left behind (reached, and
/// held for their hold time).
const fn reached_and_left(progress: Option<Progress<SVector<f64, 3>>>, count: usize) -> (usize, usize) {
    match progress {
        None => (0, 0),
        Some(Progress::Moving { index, .. }) => (index, index),
        Some(Progress::Holding { index, .. }) => (index.saturating_add(1), index),
        Some(Progress::Complete { .. } | Progress::Aborted { .. }) => (count, count),
    }
}

proptest! {
    /// A sequencer passes a waypoint exactly when its rule says it is reached and its hold time
    /// is up, never goes back, leaves itself unchanged on every rejected update, and completes
    /// once driven onto each remaining waypoint.
    ///
    /// The configurations wander near the waypoints (inside, on and outside their radii, on both
    /// sides of the leg planes), land on them exactly, jump anywhere finite or not, and come with
    /// valid and invalid time steps.
    #[test]
    fn sequencer_passes_waypoints_exactly_when_reached_and_held(
        mission in proptest::collection::vec(
            (finite_vector::<3>(), positive_scalar(), prop_oneof![2 => Just(0.0), 1 => 0.0..2.0_f64]),
            1..6,
        ),
        leg_plane in any::<bool>(),
        steps in proptest::collection::vec(
            (
                0..6_usize,
                proptest::array::uniform3(-2.0..2.0_f64),
                0.01..1.0_f64,
                0..10_u8,
                any_vector::<3>(),
                any_scalar(),
            ),
            0..40,
        ),
    ) {
        let waypoints: Vec<Waypoint<SVector<f64, 3>>> = mission
            .into_iter()
            .map(|(configuration, radius, hold_time)| {
                Waypoint::builder(configuration, radius).hold_time(hold_time).build().unwrap()
            })
            .collect();
        let count = waypoints.len();
        let rule = if leg_plane {
            SwitchingRule::AcceptanceRadiusOrLegPlane
        } else {
            SwitchingRule::AcceptanceRadius
        };
        let mission = Mission::<SVector<f64, 3>, 8>::from_waypoints(&waypoints).unwrap();
        let mut sequencer = Sequencer::new(mission, rule).unwrap();
        let mut first_configuration = None;
        let mut clock = 0.0;
        let mut reached_at = vec![0.0; count];
        for (selector, offset, time_step, kind, wild_configuration, wild_time_step) in steps {
            let near = waypoints.iter().cycle().nth(selector).unwrap();
            let configuration = match kind {
                7 => *near.configuration(),
                8 => wild_configuration,
                _ => near.configuration() + SVector::from(offset) * near.acceptance_radius(),
            };
            // A wild time step only when it is invalid, so the clock stays finite.
            let time_step = if kind == 9 && !(wild_time_step.is_finite() && wild_time_step > 0.0) {
                wild_time_step
            } else {
                time_step
            };
            let before = sequencer.progress();
            let (result, contract_held) =
                call_checking_unchanged_on_err(&mut sequencer, |sequencer| sequencer.update(&configuration, time_step));
            prop_assert!(contract_held);
            let Ok(progress) = result else {
                prop_assert!(!(is_finite(&configuration) && time_step.is_finite() && time_step > 0.0));
                continue;
            };
            clock += time_step;
            let first = *first_configuration.get_or_insert(configuration);
            let start_of =
                |index: usize| index.checked_sub(1).map_or(first, |previous| *waypoints[previous].configuration());

            let (reached_before, left_before) = reached_and_left(before, count);
            let (reached_now, left_now) = reached_and_left(Some(progress), count);
            prop_assert!(reached_now >= reached_before && left_now >= left_before);
            for index in reached_before..reached_now {
                let verdict = reached_by_rule(&configuration, &start_of(index), &waypoints[index], leg_plane);
                prop_assert_ne!(verdict, Some(false), "passed waypoint {} before reaching it", index);
                reached_at[index] = clock;
            }
            for index in left_before..left_now {
                let held = clock - reached_at[index];
                prop_assert!(held >= waypoints[index].hold_time() - 1e-9, "left waypoint {} after {}", index, held);
            }
            match progress {
                Progress::Moving { index, start, waypoint } => {
                    prop_assert_eq!(start, start_of(index));
                    prop_assert_eq!(waypoint, waypoints[index]);
                    let verdict = reached_by_rule(&configuration, &start, &waypoint, leg_plane);
                    prop_assert_ne!(verdict, Some(true), "missed reaching waypoint {}", index);
                }
                Progress::Holding { index, waypoint, elapsed } => {
                    prop_assert_eq!(waypoint, waypoints[index]);
                    prop_assert!(elapsed < waypoint.hold_time());
                    prop_assert!((elapsed - (clock - reached_at[index])).abs() <= 1e-9);
                }
                Progress::Complete { waypoint } => prop_assert_eq!(Some(&waypoint), waypoints.last()),
                Progress::Aborted { .. } => prop_assert!(false, "never aborted"),
            }
        }

        // Driven onto each target in turn with steps longer than any hold, it completes.
        for _ in 0..=count.saturating_mul(2) {
            let target = sequencer
                .progress()
                .map_or_else(|| *waypoints[0].configuration(), |progress| *progress.target());
            sequencer.update(&target, 3.0).unwrap();
        }
        prop_assert!(sequencer.is_complete(), "{:?}", sequencer.progress());
    }

    /// A waypoint either builds with every invariant holding, or reports why it can't.
    #[test]
    fn waypoint_is_valid_or_rejected(
        configuration in any_vector::<3>(),
        acceptance_radius in any_scalar(),
        speed in proptest::option::of(any_scalar()),
        hold_time in any_scalar(),
    ) {
        let mut builder = Waypoint::builder(configuration, acceptance_radius).hold_time(hold_time);
        if let Some(speed) = speed {
            builder = builder.speed(speed);
        }
        match builder.build() {
            Ok(waypoint) => {
                prop_assert!(is_finite(waypoint.configuration()));
                prop_assert!(waypoint.acceptance_radius().is_finite());
                prop_assert!(waypoint.acceptance_radius() > 0.0);
                prop_assert!(waypoint.speed().is_none_or(|speed| speed.is_finite() && speed > 0.0));
                prop_assert!(waypoint.hold_time().is_finite() && waypoint.hold_time() >= 0.0);
            }
            Err(error) => prop_assert!(matches!(
                error,
                GuidanceError::NonFinite | GuidanceError::InvalidParameter
            )),
        }
    }

    /// The configuration of a waypoint is always reached, from any finite radius.
    #[test]
    fn waypoint_reaches_itself(configuration in finite_vector::<6>(), radius in positive_scalar()) {
        let waypoint = Waypoint::new(configuration, radius).unwrap();
        prop_assert_eq!(waypoint.is_reached(&configuration), Ok(true));
    }

    /// `is_reached` never answers for a non-finite configuration.
    #[test]
    fn waypoint_refuses_non_finite_queries(query in any_vector::<2>()) {
        let waypoint = Waypoint::new(SVector::<f64, 2>::zeros(), 1.0).unwrap();
        let result = waypoint.is_reached(&query);
        prop_assert_eq!(result.is_err(), !is_finite(&query));
    }

    /// Pushing any sequence keeps the trajectory finite, ordered and within capacity with a
    /// finite duration, and every rejected push leaves it unchanged.
    #[test]
    fn trajectory_keeps_its_invariant(
        pushes in proptest::collection::vec((any_scalar(), any_vector::<2>()), 0..24),
    ) {
        let mut trajectory = Trajectory::<SVector<f64, 2>, 8>::new();
        for (time, position) in pushes {
            let point = TrajectoryPoint::new(time, Setpoint::hold(position));
            let (_, contract_held) =
                call_checking_unchanged_on_err(&mut trajectory, |trajectory| trajectory.push(point));
            prop_assert!(contract_held);
        }
        prop_assert!(trajectory.len() <= trajectory.capacity());
        for pair in trajectory.points().windows(2) {
            prop_assert!(pair[0].time < pair[1].time);
        }
        for point in trajectory.points() {
            prop_assert!(point.time.is_finite() && point.setpoint.is_finite());
        }
        prop_assert!(trajectory.duration().is_none_or(f64::is_finite));
    }

    /// A time scaling either builds and samples finite values for every finite time, or reports
    /// why it can't, from any limits including subnormals and extremes.
    #[test]
    fn time_scalings_are_finite_or_rejected(
        first in any_scalar(),
        second in any_scalar(),
        time in any_scalar(),
        fraction in 0.0..1.0_f64,
    ) {
        let results = [
            MinimumJerk::new(first).map(|scaling| check_time_scaling(&scaling, time, fraction)),
            MinimumJerk::with_limits(first, second).map(|scaling| check_time_scaling(&scaling, time, fraction)),
            Trapezoidal::new(first, second).map(|scaling| check_time_scaling(&scaling, time, fraction)),
        ];
        for result in results {
            match result {
                Ok(check) => check?,
                Err(error) => prop_assert!(matches!(
                    error,
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter
                )),
            }
        }
    }

    /// A segment with per-axis limits either builds, meets its boundaries exactly and keeps every
    /// axis finite and within its limits, or reports why it can't.
    #[test]
    fn segments_are_finite_and_within_limits_or_rejected(
        start in prop_oneof![3 => finite_vector::<3>(), 1 => any_vector::<3>()],
        goal in prop_oneof![3 => finite_vector::<3>(), 1 => any_vector::<3>()],
        max_velocity in prop_oneof![3 => positive_vector::<3>(), 1 => any_vector::<3>()],
        max_acceleration in prop_oneof![3 => positive_vector::<3>(), 1 => any_vector::<3>()],
        duration in any_scalar(),
        time in any_scalar(),
        fraction in 0.0..1.0_f64,
    ) {
        let limits = Some((&max_velocity, &max_acceleration));
        let results = [
            LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration)
                .map(|segment| check_segment(&segment, limits, time, fraction)),
            LinearSegment::minimum_jerk_with_limits(start, goal, max_velocity, max_acceleration)
                .map(|segment| check_segment(&segment, limits, time, fraction)),
            LinearSegment::minimum_jerk(start, goal, duration)
                .map(|segment| check_segment(&segment, None, time, fraction)),
        ];
        for result in results {
            match result {
                Ok(check) => check?,
                Err(error) => prop_assert!(matches!(
                    error,
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter | GuidanceError::ZeroLength
                )),
            }
        }
    }

    /// A sampler returns finite setpoints, never runs its clock backward or past the end, and
    /// leaves itself unchanged on every rejected time step.
    #[test]
    fn sampler_keeps_the_guidance_contract(
        start in finite_vector::<3>(),
        goal in finite_vector::<3>(),
        duration in positive_scalar(),
        time_steps in proptest::collection::vec(any_scalar(), 0..24),
    ) {
        let segment = LinearSegment::minimum_jerk(start, goal, duration).unwrap();
        let mut sampler = Sampler::new(segment);
        for time_step in time_steps {
            let before = sampler.elapsed();
            let (result, contract_held) =
                call_checking_unchanged_on_err(&mut sampler, |sampler| sampler.update(&(), time_step));
            prop_assert!(contract_held);
            match result {
                Ok(setpoint) => prop_assert!(setpoint.is_finite()),
                Err(error) => prop_assert!(matches!(
                    error,
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter
                )),
            }
            prop_assert!(sampler.elapsed() >= before && sampler.elapsed() <= duration);
        }
    }

    /// A slerp segment between any two orientations starts at $q_0$ and ends at $\pm q_f$ bit for
    /// bit, and every sample is finite and on the shortest arc: $s \theta$ from the start and
    /// $(1 - s) \theta$ from the goal, for both right and left perturbations.
    #[test]
    fn slerp_segments_end_exactly_and_stay_on_the_shortest_arc(
        start in any_orientation::<Right>(),
        goal in any_orientation::<Right>(),
        duration in positive_scalar(),
        time in any_scalar(),
        fraction in 0.0..1.0_f64,
    ) {
        let angle = start.unit_quaternion().angle_to(goal.unit_quaternion());
        let right = LinearSegment::minimum_jerk(start, goal, duration).unwrap();
        let left_start = So3::<f64, Left>::from_unit_quaternion(*start.unit_quaternion());
        let left_goal = So3::<f64, Left>::from_unit_quaternion(*goal.unit_quaternion());
        let left = LinearSegment::minimum_jerk(left_start, left_goal, duration).unwrap();

        prop_assert!((right.displacement().norm() - angle).abs() < 1e-12);
        prop_assert!((left.displacement().norm() - angle).abs() < 1e-12);
        prop_assert_eq!(right.sample(0.0).unwrap(), Setpoint::hold(start));
        prop_assert_eq!(left.sample(0.0).unwrap(), Setpoint::hold(left_start));
        let end = right.sample(duration).unwrap().position.unit_quaternion().coords;
        prop_assert!(end == goal.unit_quaternion().coords || end == -goal.unit_quaternion().coords);
        let left_end = left.sample(duration).unwrap().position.unit_quaternion().coords;
        prop_assert!(left_end == goal.unit_quaternion().coords || left_end == -goal.unit_quaternion().coords);

        for time in [time, duration * fraction] {
            match right.sample(time) {
                Ok(setpoint) => {
                    prop_assert!(setpoint.is_finite());
                    let path_parameter = right.scaling().sample(time).unwrap().value;
                    prop_assert!((setpoint.position.unit_quaternion().angle_to(start.unit_quaternion()) - path_parameter * angle).abs() < 1e-9);
                    prop_assert!((setpoint.position.unit_quaternion().angle_to(goal.unit_quaternion()) - (1.0 - path_parameter) * angle).abs() < 1e-9);
                    let left_setpoint = left.sample(time).unwrap();
                    prop_assert!(setpoint.position.unit_quaternion().angle_to(left_setpoint.position.unit_quaternion()) < 1e-12);
                }
                Err(error) => prop_assert!(error == GuidanceError::NonFinite && !time.is_finite()),
            }
        }
    }

    /// A planar rotation segment on `So2` ends exactly at both ends, stays on the shortest arc,
    /// and respects angular velocity and acceleration limits.
    #[test]
    fn so2_segments_stay_on_the_shortest_arc(
        start_angle in -PI..=PI,
        goal_angle in -PI..=PI,
        max_rate in 0.01..10.0_f64,
        max_accel in 0.01..10.0_f64,
        fraction in 0.0..1.0_f64,
    ) {
        let (start, goal) = (So2::from_radians(start_angle), So2::from_radians(goal_angle));
        if let Ok(segment) = LinearSegment::trapezoidal(start, goal, Vector1::new(max_rate), Vector1::new(max_accel)) {
            prop_assert_eq!(segment.sample(0.0).unwrap(), Setpoint::hold(start));
            prop_assert_eq!(segment.sample(segment.duration()).unwrap(), Setpoint::hold(goal));
            let sample = segment.sample(segment.duration() * fraction).unwrap();
            prop_assert!(sample.is_finite());
            prop_assert!(sample.velocity.x.abs() <= max_rate * (1.0 + LIMIT_TOLERANCE));
            prop_assert!(sample.acceleration.x.abs() <= max_accel * (1.0 + LIMIT_TOLERANCE));
        }
    }

    /// Via points over any trajectory either build, pass through every point exactly (position
    /// and velocity, and acceleration for the quintic) and sample finite values everywhere, or
    /// report that an interval overflows.
    #[test]
    fn via_points_meet_their_points_and_stay_finite_or_are_rejected(
        start_time in finite_scalar(),
        samples in proptest::collection::vec(
            (positive_scalar(), finite_vector::<2>(), finite_vector::<2>(), finite_vector::<2>()),
            1..8,
        ),
        time in any_scalar(),
        fraction in 0.0..1.0_f64,
    ) {
        let mut trajectory = Trajectory::<SVector<f64, 2>, 8>::new();
        let mut point_time = start_time;
        for (gap, position, velocity, acceleration) in samples {
            trajectory.push(TrajectoryPoint::new(point_time, Setpoint::new(position, velocity, acceleration))).unwrap();
            point_time += gap;
        }
        for interpolation in [Interpolation::Cubic, Interpolation::Quintic] {
            let via_points = match ViaPoints::new(trajectory, interpolation) {
                Ok(via_points) => via_points,
                Err(error) => {
                    prop_assert_eq!(error, GuidanceError::InvalidParameter);
                    continue;
                }
            };
            let points = trajectory.points();
            let (_, all_but_last) = points.split_last().unwrap();
            for point in all_but_last {
                let sample = via_points.sample(point.time - points[0].time).unwrap();
                prop_assert_eq!(sample.position, point.setpoint.position);
                prop_assert_eq!(sample.velocity, point.setpoint.velocity);
                if interpolation == Interpolation::Quintic {
                    prop_assert_eq!(sample.acceleration, point.setpoint.acceleration);
                }
            }
            for time in [time, via_points.duration() * fraction] {
                match via_points.sample(time) {
                    Ok(setpoint) => prop_assert!(setpoint.is_finite()),
                    Err(error) => prop_assert!(error == GuidanceError::NonFinite && !time.is_finite()),
                }
            }
        }
    }

    /// An orientation waypoint builds from a unit quaternion and refuses anything else, and its
    /// `is_reached` answers exactly for rotations: `NonFinite` for a non-finite quaternion,
    /// `InvalidParameter` for one off unit length.
    #[test]
    fn orientation_waypoints_check_every_quaternion(
        orientation in any_quaternion::<Right>(),
        query in any_quaternion::<Right>(),
        radius in prop_oneof![3 => positive_scalar(), 1 => Just(5e-324), 1 => Just(f64::MAX)],
    ) {
        let built = Waypoint::new(orientation, radius);
        let expected_build = if !orientation.unit_quaternion().coords.iter().all(|coord| coord.is_finite()) {
            Err(GuidanceError::NonFinite)
        } else if is_rotation(&orientation) {
            Ok(())
        } else {
            Err(GuidanceError::InvalidParameter)
        };
        prop_assert_eq!(built.map(|_| ()), expected_build);
        let waypoint = Waypoint::new(So3::<f64, Right>::identity(), radius).unwrap();
        match waypoint.is_reached(&query) {
            Ok(reached) => {
                prop_assert!(is_rotation(&query));
                // Away from the boundary, where the two ways of measuring the angle may differ in
                // the last bits, the answer matches the angle.
                let angle = query.unit_quaternion().angle();
                if angle < radius * (1.0 - 1e-9) {
                    prop_assert!(reached);
                } else if angle > radius * (1.0 + 1e-9) {
                    prop_assert!(!reached);
                }
            }
            Err(GuidanceError::NonFinite) => {
                prop_assert!(!query.unit_quaternion().coords.iter().all(|coord| coord.is_finite()));
            }
            Err(error) => {
                prop_assert_eq!(error, GuidanceError::InvalidParameter);
                prop_assert!(
                    query.unit_quaternion().coords.iter().all(|coord| coord.is_finite()) && !is_rotation(&query)
                );
            }
        }
    }

    /// A rotation with per-axis body-rate limits, between any orientations and down to subnormal
    /// angles, either builds and keeps every sample finite and within its limits, or reports why
    /// it can't.
    #[test]
    fn orientation_segments_are_finite_and_within_limits_or_rejected(
        start in any_quaternion::<Right>(),
        rotation in any_rotation_vector(),
        max_velocity in prop_oneof![3 => positive_vector::<3>(), 1 => any_vector::<3>()],
        max_acceleration in prop_oneof![3 => positive_vector::<3>(), 1 => any_vector::<3>()],
        time in any_scalar(),
        fraction in 0.0..1.0_f64,
    ) {
        let goal = start.boxplus(&rotation);
        let results = [
            LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration).map(|segment| {
                let samples = [time, segment.duration() * fraction].map(|time| segment.sample(time));
                (samples, segment.duration())
            }),
            LinearSegment::minimum_jerk_with_limits(start, goal, max_velocity, max_acceleration).map(|segment| {
                let samples = [time, segment.duration() * fraction].map(|time| segment.sample(time));
                (samples, segment.duration())
            }),
        ];
        for result in results {
            match result {
                Ok((samples, duration)) => {
                    prop_assert!(is_rotation(&start));
                    prop_assert!(duration.is_finite() && duration > 0.0);
                    for sample in samples {
                        match sample {
                            Ok(setpoint) => {
                                prop_assert!(setpoint.is_finite());
                                prop_assert!(is_rotation(&setpoint.position));
                                for axis in 0..3 {
                                    let slack = 1.0 + LIMIT_TOLERANCE;
                                    prop_assert!(setpoint.velocity[axis].abs() <= max_velocity[axis] * slack + 1e-300);
                                    prop_assert!(
                                        setpoint.acceleration[axis].abs() <= max_acceleration[axis] * slack + 1e-300
                                    );
                                }
                            }
                            Err(error) => prop_assert!(error == GuidanceError::NonFinite && !time.is_finite()),
                        }
                    }
                }
                Err(error) => prop_assert!(matches!(
                    error,
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter | GuidanceError::ZeroLength
                )),
            }
        }
    }

    /// A sequencer walks a mission of orientations: finite progress, never backward, unchanged
    /// on every rejected update, and complete once driven onto each waypoint.
    #[test]
    fn orientation_sequencer_keeps_the_guidance_contract(
        mission in proptest::collection::vec((any_orientation::<Right>(), 1.0e-6..1.0_f64), 1..5),
        leg_plane in any::<bool>(),
        steps in proptest::collection::vec((any_quaternion::<Right>(), any_scalar()), 0..16),
    ) {
        let waypoints: Vec<_> =
            mission.iter().map(|(orientation, radius)| Waypoint::new(*orientation, *radius).unwrap()).collect();
        let rule = if leg_plane { SwitchingRule::AcceptanceRadiusOrLegPlane } else { SwitchingRule::AcceptanceRadius };
        let mut sequencer = Sequencer::new(Mission::<So3<f64, Right>, 8>::from_waypoints(&waypoints).unwrap(), rule).unwrap();
        let mut furthest = 0;
        for (orientation, time_step) in steps {
            let (result, contract_held) =
                call_checking_unchanged_on_err(&mut sequencer, |sequencer| sequencer.update(&orientation, time_step));
            prop_assert!(contract_held);
            match result {
                Ok(progress) => {
                    prop_assert!(is_rotation(&orientation) && time_step.is_finite() && time_step > 0.0);
                    prop_assert!(is_rotation(progress.target()));
                    let index = match progress {
                        Progress::Moving { index, .. } | Progress::Holding { index, .. } => index,
                        Progress::Complete { .. } | Progress::Aborted { .. } => waypoints.len(),
                    };
                    prop_assert!(index >= furthest);
                    furthest = index;
                }
                Err(error) => prop_assert!(matches!(
                    error,
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter
                )),
            }
        }
        for waypoint in &waypoints {
            sequencer.update(waypoint.configuration(), 1e-3).unwrap();
            sequencer.update(waypoint.configuration(), 1e-3).unwrap();
        }
        prop_assert!(sequencer.is_complete(), "{:?}", sequencer.progress());
    }

    /// A full trajectory reports its capacity and changes nothing.
    #[test]
    fn full_trajectory_reports_capacity(position in finite_vector::<4>()) {
        let mut trajectory = Trajectory::<SVector<f64, 4>, 3>::new();
        for step in 0..3_u8 {
            trajectory.push(TrajectoryPoint::new(f64::from(step), Setpoint::hold(position))).unwrap();
        }
        let (result, contract_held) = call_checking_unchanged_on_err(&mut trajectory, |trajectory| {
            trajectory.push(TrajectoryPoint::new(10.0, Setpoint::hold(position)))
        });
        prop_assert_eq!(result, Err(GuidanceError::CapacityExceeded { capacity: 3 }));
        prop_assert!(contract_held);
    }
}

/// A line or an orbit, so one property covers both and the [`Path`] trait a caller implements
/// for a curve of their own.
#[derive(Debug, Clone, Copy)]
enum AnyPath {
    Line(Line<f64>),
    Orbit(Orbit<f64>),
}

impl Path for AnyPath {
    type Scalar = f64;

    fn project(&self, position: &Vector2<f64>) -> Result<PathPoint<f64>, GuidanceError> {
        match self {
            Self::Line(line) => line.project(position),
            Self::Orbit(orbit) => orbit.project(position),
        }
    }
}

/// Lines through two distinct finite points, and orbits either way round a finite center.
fn any_path() -> impl Strategy<Value = AnyPath> {
    prop_oneof![
        (finite_vector::<2>(), finite_vector::<2>()).prop_filter_map("distinct points", |(start, end)| Line::new(
            start, end
        )
        .ok()
        .map(AnyPath::Line)),
        (finite_vector::<2>(), positive_scalar(), any::<bool>()).prop_filter_map(
            "a valid orbit",
            |(center, radius, positive)| {
                let turn = if positive { Turn::Positive } else { Turn::Negative };
                Orbit::new(center, radius, turn).ok().map(AnyPath::Orbit)
            }
        ),
    ]
}

/// Wraps an angle into $(-\pi, \pi]$.
fn wrapped(angle: f64) -> f64 {
    let turned = angle.rem_euclid(TAU);
    if turned > PI { turned - TAU } else { turned }
}

/// Steps a path-following law and checks the guidance contract: a finite course in
/// $(-\pi, \pi]$, or an error that leaves the law unchanged. Every input here is finite and
/// moderate, so a time step in $(0, 10^3]$ is never refused.
fn check_path_law<G>(law: &mut G, state: &PathState<f64>, time_step: f64) -> Result<(), TestCaseError>
where
    G: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>> + Clone + core::fmt::Debug,
{
    let (result, contract_held) = call_checking_unchanged_on_err(law, |law| law.update(state, time_step));
    prop_assert!(contract_held);
    match result {
        Ok(setpoint) => {
            prop_assert!(setpoint.is_finite());
            prop_assert!(setpoint.course > -PI && setpoint.course <= PI);
        }
        Err(error) => {
            prop_assert!(matches!(
                error,
                GuidanceError::NonFinite | GuidanceError::InvalidParameter
            ));
            prop_assert!(
                !(time_step > 0.0 && time_step <= 1e3),
                "refused the time step {}",
                time_step
            );
        }
    }
    Ok(())
}

proptest! {
    /// Every path-following law, on any line or orbit and from any finite vehicle state,
    /// returns a finite course in $(-\pi, \pi]$, and leaves itself unchanged on every rejected
    /// time step.
    #[test]
    fn path_followers_keep_the_guidance_contract(
        path in any_path(),
        lookahead in positive_scalar(),
        gain in positive_scalar(),
        approach_angle in 1e-6..=FRAC_PI_2,
        steps in proptest::collection::vec((finite_vector::<2>(), finite_vector::<2>(), any_scalar()), 0..16),
    ) {
        let mut line_of_sight = LineOfSight::new(lookahead).unwrap();
        let mut integral_line_of_sight = IntegralLineOfSight::new(lookahead, gain).unwrap();
        let mut pure_pursuit = PurePursuit::new(lookahead).unwrap();
        let mut vector_field = VectorField::new(approach_angle, gain).unwrap();
        for (position, velocity, time_step) in steps {
            let state = PathState::new(&VehicleState::new(position, velocity), &path).unwrap();
            prop_assert!(state.cross_track_error().is_finite());
            check_path_law(&mut line_of_sight, &state, time_step)?;
            check_path_law(&mut integral_line_of_sight, &state, time_step)?;
            check_path_law(&mut pure_pursuit, &state, time_step)?;
            check_path_law(&mut vector_field, &state, time_step)?;
        }
    }

    /// A path state refuses every vehicle state with a NaN or $\pm\infty$, and otherwise has a
    /// finite cross-track error or reports the overflow.
    #[test]
    fn path_state_refuses_non_finite_vehicles(
        path in any_path(),
        position in any_vector::<2>(),
        velocity in any_vector::<2>(),
    ) {
        let vehicle = VehicleState::new(position, velocity);
        match PathState::new(&vehicle, &path) {
            Ok(state) => {
                prop_assert!(vehicle.is_finite());
                prop_assert!(state.cross_track_error().is_finite());
            }
            Err(error) => prop_assert_eq!(error, GuidanceError::NonFinite),
        }
    }

    /// A course rate limiter returns a course in $(-\pi, \pi]$ that turns at most
    /// $\dot{\chi}_{\max} \Delta t$ a step the short way round, with a rate within the limit, and
    /// leaves itself unchanged on every rejected input.
    #[test]
    fn course_rate_limiter_keeps_its_limit(
        max_course_rate in positive_scalar(),
        steps in proptest::collection::vec((any_scalar(), any_scalar(), any_scalar()), 0..24),
    ) {
        let mut limiter = CourseRateLimiter::new(max_course_rate).unwrap();
        let mut last_course = None;
        for (course, course_rate, time_step) in steps {
            let raw = CourseSetpoint::new(course, course_rate);
            let (result, contract_held) =
                call_checking_unchanged_on_err(&mut limiter, |limiter| limiter.update(&raw, time_step));
            prop_assert!(contract_held);
            match result {
                Ok(setpoint) => {
                    prop_assert!(setpoint.is_finite());
                    prop_assert!(setpoint.course > -PI && setpoint.course <= PI);
                    prop_assert!(setpoint.course_rate.abs() <= max_course_rate);
                    if let Some(last_course) = last_course {
                        let turned = wrapped(setpoint.course - last_course).abs();
                        prop_assert!(turned <= max_course_rate * time_step * (1.0 + 1e-9) + 1e-9);
                    }
                    last_course = Some(setpoint.course);
                }
                Err(error) => prop_assert!(matches!(
                    error,
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter
                )),
            }
        }
    }

    /// A loiter's time never runs backward, its turns stay finite, completion is latched, and
    /// every rejected update leaves it unchanged.
    #[test]
    fn loiter_keeps_the_guidance_contract(
        center in finite_vector::<2>(),
        radius in positive_scalar(),
        positive in any::<bool>(),
        by_turns in any::<bool>(),
        limit in positive_scalar(),
        steps in proptest::collection::vec((any_vector::<2>(), any_scalar()), 0..24),
    ) {
        let turn = if positive { Turn::Positive } else { Turn::Negative };
        let orbit = Orbit::new(center, radius, turn).unwrap();
        let limit = if by_turns { LoiterLimit::Turns(limit) } else { LoiterLimit::Time(limit) };
        let mut loiter = Loiter::new(orbit, limit).unwrap();
        let (mut last_elapsed, mut was_complete) = (0.0, false);
        for (position, time_step) in steps {
            let (result, contract_held) =
                call_checking_unchanged_on_err(&mut loiter, |loiter| loiter.update(&position, time_step));
            prop_assert!(contract_held);
            match result {
                Ok(progress) => {
                    prop_assert!(progress.elapsed.is_finite() && progress.elapsed >= last_elapsed);
                    prop_assert!(progress.turns.is_finite());
                    prop_assert!(progress.complete || !was_complete);
                    if let LoiterLimit::Time(duration) = limit {
                        prop_assert_eq!(progress.complete, progress.elapsed >= duration);
                    }
                    (last_elapsed, was_complete) = (progress.elapsed, progress.complete);
                }
                Err(error) => {
                    prop_assert!(matches!(error, GuidanceError::NonFinite | GuidanceError::InvalidParameter));
                    let moderate = is_finite(&position) && time_step > 0.0 && time_step <= 1e3;
                    prop_assert!(!moderate, "refused {:?} at {}", position, time_step);
                }
            }
        }
    }

    /// All four homing laws return finite commands bounded in norm by `max_acceleration`,
    /// reject non-finite states and non-positive time steps, and leave state unchanged on `Err`.
    #[test]
    fn homing_laws_stay_finite_and_bounded(
        navigation_constant in 0.5..10.0_f64,
        max_acceleration in 1.0..1e4_f64,
        impact_direction in finite_vector::<3>().prop_filter("nonzero impact direction", |dir| dir.norm() > 1e-3),
        pursuer_pos in finite_vector::<3>(),
        pursuer_vel in finite_vector::<3>(),
        target_pos in finite_vector::<3>(),
        target_vel in finite_vector::<3>(),
        target_acc in finite_vector::<3>(),
        time_step in any_scalar(),
    ) {
        let engagement = Engagement::new(
            VehicleState::new(pursuer_pos, pursuer_vel),
            VehicleState::new(target_pos, target_vel),
            target_acc,
        );
        let mut pure = PureProportionalNavigation::new(navigation_constant, max_acceleration).unwrap();
        let mut truth = TrueProportionalNavigation::new(navigation_constant, max_acceleration).unwrap();
        let mut apn_true = AugmentedProportionalNavigation::new(navigation_constant, max_acceleration).unwrap();
        let mut apn_pure =
            AugmentedProportionalNavigation::with_base(navigation_constant, max_acceleration, AugmentationBase::Pure)
                .unwrap();
        let mut terminal = TerminalAngleGuidance::new(impact_direction, max_acceleration).unwrap();

        for result in [
            call_checking_unchanged_on_err(&mut pure, |law| law.update(&engagement, time_step)),
            call_checking_unchanged_on_err(&mut truth, |law| law.update(&engagement, time_step)),
            call_checking_unchanged_on_err(&mut apn_true, |law| law.update(&engagement, time_step)),
            call_checking_unchanged_on_err(&mut apn_pure, |law| law.update(&engagement, time_step)),
            call_checking_unchanged_on_err(&mut terminal, |law| law.update(&engagement, time_step)),
        ] {
            let (outcome, unchanged) = result;
            prop_assert!(unchanged);
            match outcome {
                Ok(command) => {
                    prop_assert!(command.is_finite());
                    prop_assert!(command.acceleration.norm() <= max_acceleration * (1.0 + LIMIT_TOLERANCE));
                }
                Err(error) => {
                    prop_assert!(matches!(error, GuidanceError::NonFinite | GuidanceError::InvalidParameter));
                }
            }
        }
    }

    /// Dubins paths are always at least as long as the Euclidean distance, sample finite poses,
    /// and project any finite position to a finite unit-tangent `PathPoint`.
    #[test]
    fn dubins_paths_stay_finite_and_optimal(
        start_pos in (-1e4..1e4_f64, -1e4..1e4_f64).prop_map(|(x, y)| Vector2::new(x, y)),
        goal_pos in (-1e4..1e4_f64, -1e4..1e4_f64).prop_map(|(x, y)| Vector2::new(x, y)),
        start_course in -PI..PI,
        goal_course in -PI..PI,
        radius in 0.5..1e3_f64,
        query in (-1e4..1e4_f64, -1e4..1e4_f64).prop_map(|(x, y)| Vector2::new(x, y)),
        fraction in 0.0..1.0_f64,
    ) {
        let start = Pose2::new(start_pos, start_course);
        let goal = Pose2::new(goal_pos, goal_course);
        let path = DubinsPath::shortest(start, goal, radius).unwrap();
        let chord = (goal_pos - start_pos).norm();
        prop_assert!(path.length().is_finite() && path.length() + 1e-6 >= chord);
        let (pose, curvature) = path.sample(path.length() * fraction).unwrap();
        prop_assert!(pose.is_finite() && curvature.is_finite());
        prop_assert!(curvature.abs() <= (1.0 / radius) * (1.0 + LIMIT_TOLERANCE));
        let projected = path.project(&query).unwrap();
        prop_assert!((projected.tangent().norm() - 1.0).abs() < 1e-9);
        prop_assert!(projected.curvature().is_finite());
        for word in DubinsWord::ALL {
            if let Some(candidate) = DubinsPath::with_word(start, goal, radius, word).unwrap() {
                prop_assert!(path.length() <= candidate.length() + 1e-6);
            }
        }
    }

    /// Formation laws return finite setpoints, respect speed limits, and stay unchanged on error.
    #[test]
    fn formation_laws_keep_the_guidance_contract(
        along in -1e3..1e3_f64,
        across in -1e3..1e3_f64,
        gain in 0.1..20.0_f64,
        max_speed in 1.0..1e3_f64,
        lookahead in 0.5..1e3_f64,
        leader_pos in any_vector::<2>(),
        leader_vel in any_vector::<2>(),
        leader_heading in any_scalar(),
        leader_turn_rate in any_scalar(),
        follower_pos in any_vector::<2>(),
        follower_vel in any_vector::<2>(),
        time_step in any_scalar(),
    ) {
        let offset = FormationOffset::new(along, across);
        let state = FormationState::new(
            VehicleState::new(follower_pos, follower_vel),
            LeaderState::new(VehicleState::new(leader_pos, leader_vel), leader_heading, leader_turn_rate),
        );
        let mut leader_follower = LeaderFollower::with_max_speed(offset, gain, max_speed).unwrap();
        let (lf_result, lf_unchanged) =
            call_checking_unchanged_on_err(&mut leader_follower, |law| law.update(&state, time_step));
        prop_assert!(lf_unchanged);
        match lf_result {
            Ok(setpoint) => {
                prop_assert!(setpoint.is_finite());
                prop_assert!(setpoint.velocity.norm() <= max_speed * (1.0 + LIMIT_TOLERANCE));
            }
            Err(error) => prop_assert!(matches!(error, GuidanceError::NonFinite | GuidanceError::InvalidParameter)),
        }

        let mut course_follower = CourseLeaderFollower::new(offset, lookahead).unwrap();
        let (cf_result, cf_unchanged) =
            call_checking_unchanged_on_err(&mut course_follower, |law| law.update(&state, time_step));
        prop_assert!(cf_unchanged);
        match cf_result {
            Ok(setpoint) => {
                prop_assert!(setpoint.is_finite());
                prop_assert!(setpoint.course > -PI && setpoint.course <= PI);
            }
            Err(error) => prop_assert!(matches!(error, GuidanceError::NonFinite | GuidanceError::InvalidParameter)),
        }
    }
}
