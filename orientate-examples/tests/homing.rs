//! Closed-loop homing tests verifying PN laws against target models and interceptor dynamics.

use nalgebra::{Vector2, Vector3};
use orientate::vehicle::pronav::{
    AccelerationSetpoint, AugmentationBase, AugmentedProportionalNavigation, Engagement, PureProportionalNavigation,
    TerminalAngleGuidance, TrueProportionalNavigation,
};
use orientate::{Guidance, GuidanceError};
use orientate_examples::homing::{
    ConstantAccelerationTarget, ConstantVelocityTarget, HomingVehicle, StationaryTarget, TargetModel, WeavingTarget,
};
use orientate_examples::metrics::MissDistanceMetrics;

/// Runs a homing simulation until range stops closing or `max_steps` elapses.
fn run_homing<G, M, const N: usize>(
    law: &mut G,
    pursuer: &mut HomingVehicle<f64, N>,
    target: &M,
    time_step: f64,
    max_steps: u32,
) -> Result<MissDistanceMetrics<f64, N>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = Engagement<f64, N>, Setpoint = AccelerationSetpoint<f64, N>>,
    M: TargetModel<N, Scalar = f64>,
{
    let mut metrics = MissDistanceMetrics::new();
    let mut passed_closest = false;
    let mut previous_range = f64::INFINITY;
    for step in 0..max_steps {
        let time = f64::from(step) * time_step;
        let (target_state, target_acceleration) = target.state(time)?;
        let engagement = pursuer.engagement(&target_state, &target_acceleration);
        let range = (target_state.position - *pursuer.position()).norm();
        let command = law.update(&engagement, time_step)?.acceleration;
        if !command.iter().all(|value| value.is_finite()) || command.norm() > 1e6 {
            return Err(GuidanceError::NonFinite);
        }
        metrics.record(time, &engagement, &command)?;
        if range > previous_range && range < 50.0 {
            passed_closest = true;
        }
        if passed_closest || range < 1e-3 {
            break;
        }
        previous_range = range;
        pursuer.step(&command, time_step)?;
    }
    Ok(metrics)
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
                    .unwrap()
                    .miss_distance()
                    .unwrap()
            },
            {
                let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, -40.0), 200.0, 0.0).unwrap();
                let mut law = TrueProportionalNavigation::new(4.0, 200.0).unwrap();
                run_homing(&mut law, &mut pursuer, &stationary, time_step, 10_000)
                    .unwrap()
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
                    .unwrap()
                    .miss_distance()
                    .unwrap()
            },
            {
                let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(300.0, 0.0), 200.0, 0.0).unwrap();
                let mut law = TrueProportionalNavigation::new(4.0, 200.0).unwrap();
                run_homing(&mut law, &mut pursuer, &crossing, time_step, 10_000)
                    .unwrap()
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

    let pure_metrics = run_homing(&mut pure, &mut pure_pursuer, &target, 0.005, 10_000).unwrap();
    let true_metrics = run_homing(&mut truth, &mut true_pursuer, &target, 0.005, 10_000).unwrap();
    assert!(pure_metrics.miss_distance().unwrap() < 0.5, "{pure_metrics:?}");
    assert!(true_metrics.miss_distance().unwrap() < 0.5, "{true_metrics:?}");
    assert!(pure_metrics.peak_acceleration() <= max_accel + 1e-12);
    assert!(true_metrics.peak_acceleration() <= max_accel + 1e-12);
}

#[test]
fn augmented_pn_outperforms_pn_against_maneuvering_targets() {
    let step_maneuver = ConstantAccelerationTarget::new(
        Vector2::new(5000.0, 0.0),
        Vector2::new(-100.0, 0.0),
        Vector2::new(0.0, 15.0),
    )
    .unwrap();
    let max_accel = 250.0;
    let time_constant = 0.25;
    let time_step = 0.005;

    let mut tpn = TrueProportionalNavigation::new(4.0, max_accel).unwrap();
    let mut apn_true = AugmentedProportionalNavigation::new(4.0, max_accel).unwrap();
    let mut apn_pure = AugmentedProportionalNavigation::with_base(4.0, max_accel, AugmentationBase::Pure).unwrap();

    let mut tpn_vehicle =
        HomingVehicle::new(Vector2::zeros(), Vector2::new(600.0, 0.0), max_accel, time_constant).unwrap();
    let mut apn_true_vehicle = tpn_vehicle;
    let mut apn_pure_vehicle = tpn_vehicle;

    let tpn_metrics = run_homing(&mut tpn, &mut tpn_vehicle, &step_maneuver, time_step, 10_000).unwrap();
    let apn_true_metrics = run_homing(&mut apn_true, &mut apn_true_vehicle, &step_maneuver, time_step, 10_000).unwrap();
    let apn_pure_metrics = run_homing(&mut apn_pure, &mut apn_pure_vehicle, &step_maneuver, time_step, 10_000).unwrap();

    assert!(apn_true_metrics.miss_distance().unwrap() < 0.5, "{apn_true_metrics:?}");
    assert!(apn_pure_metrics.miss_distance().unwrap() < 0.5, "{apn_pure_metrics:?}");
    assert!(
        apn_true_metrics.control_effort() < tpn_metrics.control_effort(),
        "APN effort {} should beat TPN effort {}",
        apn_true_metrics.control_effort(),
        tpn_metrics.control_effort()
    );

    // Weaving target in 3D with autopilot lag.
    let weave = WeavingTarget::new(
        Vector3::new(4500.0, 200.0, 0.0),
        Vector3::new(-120.0, 0.0, 0.0),
        Vector3::new(0.0, 20.0, 12.0),
        0.8,
    )
    .unwrap();
    let mut apn_3d = AugmentedProportionalNavigation::new(4.0, max_accel).unwrap();
    let mut vehicle_3d = HomingVehicle::new(Vector3::zeros(), Vector3::new(600.0, 0.0, 0.0), max_accel, 0.15).unwrap();
    let weave_metrics = run_homing(&mut apn_3d, &mut vehicle_3d, &weave, time_step, 10_000).unwrap();
    assert!(weave_metrics.miss_distance().unwrap() < 1.0, "{weave_metrics:?}");
}

#[test]
fn terminal_angle_guidance_hits_requested_impact_direction() {
    let stationary = StationaryTarget::new(Vector2::new(2000.0, 0.0)).unwrap();
    let desired = Vector2::new(0.0, -1.0);
    let mut law = TerminalAngleGuidance::new(desired, 200.0).unwrap();
    let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(200.0, 0.0), 200.0, 0.0).unwrap();
    let metrics = run_homing(&mut law, &mut pursuer, &stationary, 0.005, 10_000).unwrap();
    assert!(metrics.miss_distance().unwrap() < 0.5, "{metrics:?}");
    let impact_velocity = -metrics.closest_relative_velocity().unwrap();
    let cosine = impact_velocity.normalize().dot(&desired);
    assert!(
        cosine > 0.995,
        "2D impact direction {impact_velocity:?} missed desired {desired:?} (cos = {cosine})"
    );

    // 3D oblique dive angle.
    let target_3d = StationaryTarget::new(Vector3::new(2500.0, 0.0, 0.0)).unwrap();
    let desired_3d = Vector3::new(0.5, -0.5, -1.0).normalize();
    let mut law_3d = TerminalAngleGuidance::new(desired_3d, 200.0).unwrap();
    let mut pursuer_3d = HomingVehicle::new(Vector3::zeros(), Vector3::new(250.0, 0.0, 0.0), 200.0, 0.0).unwrap();
    let metrics_3d = run_homing(&mut law_3d, &mut pursuer_3d, &target_3d, 0.005, 10_000).unwrap();
    assert!(metrics_3d.miss_distance().unwrap() < 0.5, "{metrics_3d:?}");
    let impact_3d = -metrics_3d.closest_relative_velocity().unwrap().normalize();
    let cosine_3d = impact_3d.dot(&desired_3d);
    assert!(
        cosine_3d > 0.99,
        "3D impact direction {impact_3d:?} missed desired {desired_3d:?} (cos = {cosine_3d})"
    );
}
