//! Property tests for the core contracts: every accepted value is finite and in range, every
//! rejected call leaves state unchanged, and fixed-capacity storage never overflows.

mod common;

use common::{
    any_scalar, any_vector, call_checking_unchanged_on_err, finite_scalar, finite_vector, is_finite, positive_scalar,
    positive_vector,
};
use nalgebra::{Quaternion, SVector, UnitQuaternion};
use orientate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal};
use orientate::{
    Guidance, GuidanceError, Interpolation, LinearSegment, OrientationSetpoint, Reference, Sampler, Setpoint,
    SlerpSegment, Trajectory, TrajectoryPoint, ViaPoints, Waypoint,
};
use proptest::prelude::*;

/// Orientations from every direction in $\mathbb{R}^4$ away from the origin, normalized, so both
/// signs of each rotation occur.
fn any_orientation() -> impl Strategy<Value = UnitQuaternion<f64>> {
    proptest::array::uniform4(-1.0..1.0_f64)
        .prop_filter("away from the origin", |coords| {
            coords.iter().map(|coord| coord * coord).sum::<f64>() > 1e-6
        })
        .prop_map(|[w, i, j, k]| UnitQuaternion::from_quaternion(Quaternion::new(w, i, j, k)))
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
    segment: &LinearSegment<f64, 3, S>,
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

proptest! {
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
        let mut trajectory = Trajectory::<f64, 2, 8>::new();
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
                    GuidanceError::NonFinite | GuidanceError::InvalidParameter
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
    /// $(1 - s) \theta$ from the goal.
    #[test]
    fn slerp_segments_end_exactly_and_stay_on_the_shortest_arc(
        start in any_orientation(),
        goal in any_orientation(),
        duration in positive_scalar(),
        time in any_scalar(),
        fraction in 0.0..1.0_f64,
    ) {
        let segment = SlerpSegment::minimum_jerk(start, goal, duration).unwrap();
        let angle = start.angle_to(&goal);
        prop_assert!((segment.rotation().norm() - angle).abs() < 1e-12);
        prop_assert_eq!(segment.sample(0.0).unwrap(), OrientationSetpoint::hold(start));
        let end = segment.sample(duration).unwrap().orientation;
        prop_assert!(end.coords == goal.coords || end.coords == -goal.coords);
        for time in [time, duration * fraction] {
            match segment.sample(time) {
                Ok(setpoint) => {
                    prop_assert!(setpoint.is_finite());
                    let path_parameter = segment.scaling().sample(time).unwrap().value;
                    prop_assert!((setpoint.orientation.angle_to(&start) - path_parameter * angle).abs() < 1e-9);
                    prop_assert!((setpoint.orientation.angle_to(&goal) - (1.0 - path_parameter) * angle).abs() < 1e-9);
                }
                Err(error) => prop_assert!(error == GuidanceError::NonFinite && !time.is_finite()),
            }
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
        let mut trajectory = Trajectory::<f64, 2, 8>::new();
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

    /// A full trajectory reports its capacity and changes nothing.
    #[test]
    fn full_trajectory_reports_capacity(position in finite_vector::<4>()) {
        let mut trajectory = Trajectory::<f64, 4, 3>::new();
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
