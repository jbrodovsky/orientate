//! Property tests for the core contracts: every accepted value is finite and in range, every
//! rejected call leaves state unchanged, and fixed-capacity storage never overflows.

mod common;

use common::{any_scalar, any_vector, call_checking_unchanged_on_err, finite_vector, is_finite, positive_scalar};
use nalgebra::SVector;
use orientate::time_scaling::{MinimumJerk, TimeScaling, Trapezoidal};
use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint, Waypoint};
use proptest::prelude::*;

/// Checks a built time scaling: a finite duration $T > 0$, and finite samples at `time` and at
/// `fraction` of the way through, or `NonFinite` for a non-finite time.
fn check_time_scaling(scaling: &impl TimeScaling<Scalar = f64>, time: f64, fraction: f64) -> Result<(), TestCaseError> {
    let duration = scaling.duration();
    prop_assert!(duration.is_finite() && duration > 0.0);
    for time in [time, duration * fraction] {
        match scaling.sample(time) {
            Ok(sample) => {
                prop_assert!(sample.value.is_finite() && sample.rate.is_finite() && sample.acceleration.is_finite());
            }
            Err(error) => prop_assert!(error == GuidanceError::NonFinite && !time.is_finite()),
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
