//! Closed-loop homing tests verifying PN laws against target models and interceptor dynamics.

use nalgebra::{Vector2, Vector3};
use orientate::Guidance;
use orientate::vehicle::pronav::{
    AccelerationSetpoint, Engagement, PureProportionalNavigation, TrueProportionalNavigation,
};
use orientate_examples::homing::{ConstantVelocityTarget, HomingVehicle, StationaryTarget, TargetModel};
use orientate_examples::metrics::MissDistanceMetrics;

/// Runs a homing simulation until range stops closing or `max_steps` elapses.
fn run_homing<G, M, const N: usize>(
    law: &mut G,
    pursuer: &mut HomingVehicle<f64, N>,
    target: &M,
    time_step: f64,
    max_steps: u32,
) -> MissDistanceMetrics<f64, N>
where
    G: Guidance<Scalar = f64, State = Engagement<f64, N>, Setpoint = AccelerationSetpoint<f64, N>>,
    M: TargetModel<N, Scalar = f64>,
{
    let mut metrics = MissDistanceMetrics::new();
    let mut passed_closest = false;
    let mut previous_range = f64::INFINITY;
    for step in 0..max_steps {
        let time = f64::from(step) * time_step;
        let (target_state, target_acceleration) = target.state(time).unwrap();
        let engagement = pursuer.engagement(&target_state, &target_acceleration);
        let range = (target_state.position - *pursuer.position()).norm();
        let command = law.update(&engagement, time_step).unwrap().acceleration;
        assert!(command.norm() <= 1e6 && command.iter().all(|value| value.is_finite()));
        metrics.record(time, &engagement, &command).unwrap();
        if range > previous_range && range < 50.0 {
            passed_closest = true;
        }
        if passed_closest || range < 1e-3 {
            break;
        }
        previous_range = range;
        pursuer.step(&command, time_step).unwrap();
    }
    metrics
}

#[test]
fn pure_and_true_pn_intercept_stationary_and_crossing_targets_2d() {
    let time_step = 0.005;
    let stationary = StationaryTarget::new(Vector2::new(5000.0, 800.0)).unwrap();
    let crossing = ConstantVelocityTarget::new(Vector2::new(5000.0, 0.0), Vector2::new(-150.0, 80.0)).unwrap();

    for (name, target_miss_pure, target_miss_true) in [
        (
            "stationary",
            {
                let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, -40.0), 200.0, 0.0).unwrap();
                let mut law = PureProportionalNavigation::new(4.0, 200.0).unwrap();
                run_homing(&mut law, &mut pursuer, &stationary, time_step, 10_000)
                    .miss_distance()
                    .unwrap()
            },
            {
                let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, -40.0), 200.0, 0.0).unwrap();
                let mut law = TrueProportionalNavigation::new(4.0, 200.0).unwrap();
                run_homing(&mut law, &mut pursuer, &stationary, time_step, 10_000)
                    .miss_distance()
                    .unwrap()
            },
        ),
        (
            "crossing",
            {
                let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, 0.0), 200.0, 0.0).unwrap();
                let mut law = PureProportionalNavigation::new(4.0, 200.0).unwrap();
                run_homing(&mut law, &mut pursuer, &crossing, time_step, 10_000)
                    .miss_distance()
                    .unwrap()
            },
            {
                let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, 0.0), 200.0, 0.0).unwrap();
                let mut law = TrueProportionalNavigation::new(4.0, 200.0).unwrap();
                run_homing(&mut law, &mut pursuer, &crossing, time_step, 10_000)
                    .miss_distance()
                    .unwrap()
            },
        ),
    ] {
        assert!(target_miss_pure < 0.5, "{name} PPN miss: {target_miss_pure} m");
        assert!(target_miss_true < 0.5, "{name} TPN miss: {target_miss_true} m");
    }
}

#[test]
fn pure_and_true_pn_intercept_crossing_target_3d_with_saturation() {
    let target =
        ConstantVelocityTarget::new(Vector3::new(4000.0, 600.0, -300.0), Vector3::new(-120.0, -50.0, 40.0)).unwrap();
    let max_accel = 150.0;
    let mut pure_pursuer =
        HomingVehicle::new(Vector3::zeros(), Vector3::new(280.0, 0.0, 20.0), max_accel, 0.0).unwrap();
    let mut true_pursuer = pure_pursuer;
    let mut pure = PureProportionalNavigation::new(4.0, max_accel).unwrap();
    let mut truth = TrueProportionalNavigation::new(4.0, max_accel).unwrap();

    let pure_metrics = run_homing(&mut pure, &mut pure_pursuer, &target, 0.005, 10_000);
    let true_metrics = run_homing(&mut truth, &mut true_pursuer, &target, 0.005, 10_000);
    assert!(pure_metrics.miss_distance().unwrap() < 0.5, "{pure_metrics:?}");
    assert!(true_metrics.miss_distance().unwrap() < 0.5, "{true_metrics:?}");
    assert!(pure_metrics.peak_acceleration() <= max_accel + 1e-12);
    assert!(true_metrics.peak_acceleration() <= max_accel + 1e-12);
}
