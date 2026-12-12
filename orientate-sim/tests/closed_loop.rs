//! Closed-loop check of the `Guidance` contract on the double-integrator plant.
//!
//! A test-local minimum-jerk law (the real generator lands in v0.2) feeds a PD tracker with
//! feedforward. With exact feedforward and zero initial error the plant should follow the
//! reference to integration accuracy, on any number of axes.

use nalgebra::SVector;
use orientate::{Guidance, GuidanceError, Setpoint};
use orientate_sim::metrics::TrackingMetrics;
use orientate_sim::plant::DoubleIntegrator;

/// Rest-to-rest minimum jerk from `start` to `goal` over `duration`, with $\tau = t / T$:
/// $q = q_0 + (q_f - q_0)(10\tau^3 - 15\tau^4 + 6\tau^5)$.
///
/// The setpoint returned by `update` is for the current time; the law then advances its clock by
/// the time step.
#[derive(Debug)]
struct MinimumJerk<const N: usize> {
    start: SVector<f64, N>,
    goal: SVector<f64, N>,
    duration: f64,
    time: f64,
}

impl<const N: usize> Guidance for MinimumJerk<N> {
    type Scalar = f64;
    type State = SVector<f64, N>;
    type Setpoint = Setpoint<f64, N>;

    fn update(&mut self, configuration: &SVector<f64, N>, time_step: f64) -> Result<Setpoint<f64, N>, GuidanceError> {
        if !time_step.is_finite() || !configuration.iter().all(|component| component.is_finite()) {
            return Err(GuidanceError::NonFinite);
        }
        if time_step <= 0.0 {
            return Err(GuidanceError::InvalidParameter);
        }
        let normalized_time = (self.time / self.duration).min(1.0);
        self.time += time_step;
        let shape = 10.0 * normalized_time.powi(3) - 15.0 * normalized_time.powi(4) + 6.0 * normalized_time.powi(5);
        let shape_rate = (30.0 * normalized_time.powi(2) - 60.0 * normalized_time.powi(3)
            + 30.0 * normalized_time.powi(4))
            / self.duration;
        let shape_acceleration = (60.0 * normalized_time - 180.0 * normalized_time.powi(2)
            + 120.0 * normalized_time.powi(3))
            / self.duration.powi(2);
        let displacement = self.goal - self.start;
        Ok(Setpoint::new(
            self.start + displacement * shape,
            displacement * shape_rate,
            displacement * shape_acceleration,
        ))
    }

    fn reset(&mut self) {
        self.time = 0.0;
    }
}

/// Checks the input half of the `Guidance` contract: a non-finite state or time step returns
/// `NonFinite`, a finite time step that is not $> 0$ returns `InvalidParameter`, and a rejected
/// call leaves the law unchanged (compared through `Debug`).
fn assert_rejects_bad_input<G, const N: usize>(law: &mut G, state: &SVector<f64, N>)
where
    G: Guidance<Scalar = f64, State = SVector<f64, N>, Setpoint = Setpoint<f64, N>> + core::fmt::Debug,
{
    let before = format!("{law:?}");
    let cases = [
        (SVector::repeat(f64::NAN), 0.01, GuidanceError::NonFinite),
        (SVector::repeat(f64::NEG_INFINITY), 0.01, GuidanceError::NonFinite),
        (*state, f64::NAN, GuidanceError::NonFinite),
        (*state, f64::INFINITY, GuidanceError::NonFinite),
        (*state, 0.0, GuidanceError::InvalidParameter),
        (*state, -0.01, GuidanceError::InvalidParameter),
    ];
    for (bad_state, time_step, expected) in cases {
        assert_eq!(law.update(&bad_state, time_step), Err(expected));
        assert_eq!(format!("{law:?}"), before, "a rejected update changed the law");
    }
}

/// Runs any configuration-space law against the plant with a PD tracker and returns the metrics.
///
/// Generic over the law, so every configuration-space law in v0.2 can reuse it. Checks the
/// input contract with [`assert_rejects_bad_input`] before the run.
fn run<G, const N: usize>(
    law: &mut G,
    plant: &mut DoubleIntegrator<f64, N>,
    time_step: f64,
    steps: u32,
) -> Result<TrackingMetrics<f64>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = SVector<f64, N>, Setpoint = Setpoint<f64, N>> + core::fmt::Debug,
{
    assert_rejects_bad_input(law, plant.position());
    let (position_gain, velocity_gain) = (25.0, 10.0);
    let mut metrics = TrackingMetrics::new();
    for _ in 0..steps {
        let setpoint = law.update(plant.position(), time_step)?;
        metrics.record(&setpoint.position, plant.position())?;
        let acceleration = setpoint.acceleration
            + (setpoint.position - plant.position()) * position_gain
            + (setpoint.velocity - plant.velocity()) * velocity_gain;
        plant.step(&acceleration, time_step)?;
    }
    Ok(metrics)
}

#[test]
fn arm_joints_track_minimum_jerk() {
    let start = SVector::<f64, 6>::zeros();
    let goal = SVector::<f64, 6>::from([0.0, -0.5, 1.2, 0.0, 0.8, -1.0]);
    let mut law = MinimumJerk {
        start,
        goal,
        duration: 2.0,
        time: 0.0,
    };
    let mut plant = DoubleIntegrator::new(start).unwrap();
    let metrics = run(&mut law, &mut plant, 0.001, 3000).unwrap();
    assert!(metrics.max_error().unwrap() < 1e-3, "{metrics:?}");
    assert!((goal - plant.position()).norm() < 1e-4);
}

#[test]
fn planar_position_tracks_and_resets() {
    let start = SVector::<f64, 2>::new(10.0, -5.0);
    let goal = SVector::<f64, 2>::new(-20.0, 40.0);
    let mut law = MinimumJerk {
        start,
        goal,
        duration: 10.0,
        time: 0.0,
    };
    let mut plant = DoubleIntegrator::new(start).unwrap();
    let metrics = run(&mut law, &mut plant, 0.01, 1500).unwrap();
    assert!(metrics.rms_error().unwrap() < 1e-2, "{metrics:?}");
    assert!((goal - plant.position()).norm() < 1e-4);

    law.reset();
    let restart = law.update(plant.position(), 1e-9).unwrap();
    assert!((restart.position - start).norm() < 1e-6);
}

#[test]
fn saturated_plant_lags_but_stays_finite() {
    let start = SVector::<f64, 3>::zeros();
    let goal = SVector::<f64, 3>::new(5.0, 0.0, 0.0);
    let mut law = MinimumJerk {
        start,
        goal,
        duration: 1.0,
        time: 0.0,
    };
    let mut plant = DoubleIntegrator::builder(start).max_acceleration(2.0).build().unwrap();
    let metrics = run(&mut law, &mut plant, 0.01, 1000).unwrap();
    assert!(
        metrics.max_error().unwrap() > 0.1,
        "saturation should cause lag: {metrics:?}"
    );
    assert!(plant.position().iter().all(|component| component.is_finite()));
    assert!((goal - plant.position()).norm() < 1e-2);
}
