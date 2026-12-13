//! Closed-loop checks of the configuration-space laws on the double-integrator plant.
//!
//! A `Sampler` plays a `LinearSegment` or `ViaPoints` back to a PD tracker with feedforward.
//! With exact feedforward and zero initial error the plant follows the reference to integration
//! accuracy, on any number of axes, and a segment built within per-axis limits keeps its
//! feedforward within them.

use nalgebra::SVector;
use orientate::{
    Guidance, GuidanceError, Interpolation, LinearSegment, Sampler, Setpoint, Trajectory, TrajectoryPoint, ViaPoints,
};
use orientate_sim::metrics::TrackingMetrics;
use orientate_sim::plant::DoubleIntegrator;

/// The outcome of one closed-loop run.
#[derive(Debug)]
struct Run<const N: usize> {
    metrics: TrackingMetrics<f64>,
    /// The largest $|\dot{q}_{d,j}|$ the law commanded on each axis.
    peak_velocity: SVector<f64, N>,
    /// The largest $|\ddot{q}_{d,j}|$ the law commanded on each axis.
    peak_acceleration: SVector<f64, N>,
}

/// Checks the time-step half of the `Guidance` contract: a non-finite time step returns
/// `NonFinite`, a finite one that is not $> 0$ returns `InvalidParameter`, and a rejected call
/// leaves the law unchanged (compared through `Debug`).
fn assert_rejects_bad_time_steps<G: Guidance<Scalar = f64> + core::fmt::Debug>(law: &mut G, state: &G::State) {
    let before = format!("{law:?}");
    let cases = [
        (f64::NAN, GuidanceError::NonFinite),
        (f64::INFINITY, GuidanceError::NonFinite),
        (0.0, GuidanceError::InvalidParameter),
        (-0.01, GuidanceError::InvalidParameter),
    ];
    for (time_step, expected) in cases {
        assert_eq!(law.update(state, time_step).err(), Some(expected));
        assert_eq!(format!("{law:?}"), before, "a rejected update changed the law");
    }
}

/// Runs any configuration-space law against the plant with a PD tracker.
///
/// Generic over the law and over what it reads: `observe` turns the plant into the law's
/// state, so open-loop laws (`State = ()`) and laws that read the configuration share one
/// harness. Checks the time-step contract with [`assert_rejects_bad_time_steps`] first.
fn run<G, const N: usize>(
    law: &mut G,
    observe: impl Fn(&DoubleIntegrator<f64, N>) -> G::State,
    plant: &mut DoubleIntegrator<f64, N>,
    time_step: f64,
    steps: u32,
) -> Result<Run<N>, GuidanceError>
where
    G: Guidance<Scalar = f64, Setpoint = Setpoint<f64, N>> + core::fmt::Debug,
{
    assert_rejects_bad_time_steps(law, &observe(plant));
    let (position_gain, velocity_gain) = (25.0, 10.0);
    let mut run = Run::<N> {
        metrics: TrackingMetrics::new(),
        peak_velocity: SVector::zeros(),
        peak_acceleration: SVector::zeros(),
    };
    for _ in 0..steps {
        let setpoint: Setpoint<f64, N> = law.update(&observe(plant), time_step)?;
        if !setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        run.metrics.record(&setpoint.position, plant.position())?;
        run.peak_velocity = run
            .peak_velocity
            .zip_map(&setpoint.velocity, |peak, value| peak.max(value.abs()));
        run.peak_acceleration = run
            .peak_acceleration
            .zip_map(&setpoint.acceleration, |peak, value| peak.max(value.abs()));
        let acceleration = setpoint.acceleration
            + (setpoint.position - plant.position()) * position_gain
            + (setpoint.velocity - plant.velocity()) * velocity_gain;
        plant.step(&acceleration, time_step)?;
    }
    Ok(run)
}

#[test]
fn arm_joints_track_minimum_jerk() {
    let start = SVector::<f64, 6>::zeros();
    let goal = SVector::<f64, 6>::from([0.0, -0.5, 1.2, 0.0, 0.8, -1.0]);
    let mut law = Sampler::new(LinearSegment::minimum_jerk(start, goal, 2.0).unwrap());
    let mut plant = DoubleIntegrator::new(start).unwrap();
    let run = run(&mut law, |_| (), &mut plant, 0.001, 3000).unwrap();
    // The plant holds each acceleration for a step, lagging the feedforward by half a step:
    // the error is about jerk * time_step / (2 * position_gain) = 9 * 0.001 / 50 on joint 3.
    assert!(run.metrics.max_error().unwrap() < 5e-4, "{run:?}");
    assert!((goal - plant.position()).norm() < 1e-4);
    assert!(law.is_complete());
}

#[test]
fn planar_trapezoid_tracks_within_axis_limits() {
    let start = SVector::<f64, 2>::new(10.0, -5.0);
    let goal = SVector::<f64, 2>::new(-20.0, 40.0);
    let max_velocity = SVector::<f64, 2>::new(4.0, 5.0);
    let max_acceleration = SVector::<f64, 2>::new(1.0, 2.0);
    let segment = LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration).unwrap();
    let mut law = Sampler::new(segment);
    let mut plant = DoubleIntegrator::new(start).unwrap();
    let run = run(&mut law, |_| (), &mut plant, 0.01, 1500).unwrap();
    // The trapezoid's acceleration steps, which a PD tracker on a discrete plant follows to
    // within a few millimeters.
    assert!(run.metrics.rms_error().unwrap() < 1e-2, "{run:?}");
    assert!((goal - plant.position()).norm() < 1e-4);
    assert!(run.peak_velocity <= max_velocity * (1.0 + 1e-12), "{run:?}");
    assert!(run.peak_acceleration <= max_acceleration * (1.0 + 1e-12), "{run:?}");
    // Axis 1 moves 45 m at up to 5 m/s, the longest move, so it reaches its velocity limit.
    assert!((run.peak_velocity[1] - 5.0).abs() < 1e-9, "{run:?}");

    law.reset();
    let restart = law.update(&(), 0.01).unwrap();
    assert_eq!(restart, Setpoint::hold(start));
}

#[test]
fn saturated_plant_lags_but_stays_finite() {
    let start = SVector::<f64, 3>::zeros();
    let goal = SVector::<f64, 3>::new(5.0, 0.0, 0.0);
    let mut law = Sampler::new(LinearSegment::minimum_jerk(start, goal, 1.0).unwrap());
    let mut plant = DoubleIntegrator::builder(start).max_acceleration(2.0).build().unwrap();
    let run = run(&mut law, |_| (), &mut plant, 0.01, 1000).unwrap();
    assert!(
        run.metrics.max_error().unwrap() > 0.1,
        "saturation should cause lag: {run:?}"
    );
    assert!(plant.position().iter().all(|component| component.is_finite()));
    assert!((goal - plant.position()).norm() < 1e-2);
}

#[test]
fn arm_joints_track_via_points_through_motion() {
    // Four joint-space via points, the middle two passed through in motion.
    let point = |time: f64, position: [f64; 3], velocity: [f64; 3]| {
        TrajectoryPoint::new(
            time,
            Setpoint::new(SVector::from(position), SVector::from(velocity), SVector::zeros()),
        )
    };
    let points = [
        point(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        point(1.0, [0.5, -0.3, 0.8], [0.6, -0.2, 0.4]),
        point(2.5, [1.2, 0.1, 1.0], [0.3, 0.4, -0.1]),
        point(3.5, [1.0, 0.5, 0.9], [0.0, 0.0, 0.0]),
    ];
    let trajectory = Trajectory::<f64, 3, 16>::from_points(&points).unwrap();
    for interpolation in [Interpolation::Quintic, Interpolation::Cubic] {
        let mut law = Sampler::new(ViaPoints::new(trajectory, interpolation).unwrap());
        let mut plant = DoubleIntegrator::new(SVector::zeros()).unwrap();
        let run = run(&mut law, |_| (), &mut plant, 0.001, 5000).unwrap();
        // As for minimum jerk, the error is the plant's zero-order hold on the feedforward.
        assert!(run.metrics.max_error().unwrap() < 5e-4, "{interpolation:?}: {run:?}");
        assert!((SVector::<f64, 3>::from([1.0, 0.5, 0.9]) - plant.position()).norm() < 1e-4);
        assert!(law.is_complete());
    }
}
