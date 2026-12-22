//! Compares true PN, augmented PN (true and pure bases) and terminal-angle guidance.
//!
//! Run it with `cargo run -p orientate-examples --example homing_intercept`.

use std::error::Error;

use nalgebra::Vector2;
use orientate::vehicle::pronav::{
    AccelerationSetpoint, AugmentationBase, AugmentedProportionalNavigation, Engagement, TerminalAngleGuidance,
    TrueProportionalNavigation,
};
use orientate::{Guidance, GuidanceError};
use orientate_examples::harness::{Options, require};
use orientate_examples::homing::{ConstantAccelerationTarget, HomingVehicle, StationaryTarget, TargetModel};
use orientate_examples::metrics::MissDistanceMetrics;

fn simulate<G, M>(
    law: &mut G,
    pursuer: &mut HomingVehicle<f64, 2>,
    target: &M,
    time_step: f64,
    max_steps: u32,
) -> Result<MissDistanceMetrics<f64, 2>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = Engagement<f64, 2>, Setpoint = AccelerationSetpoint<f64, 2>>,
    M: TargetModel<2, Scalar = f64>,
{
    let mut metrics = MissDistanceMetrics::new();
    let mut previous_range = f64::INFINITY;
    for step in 0..max_steps {
        let time = f64::from(step) * time_step;
        let (target_state, target_acceleration) = target.state(time)?;
        let engagement = pursuer.engagement(&target_state, &target_acceleration);
        let range = (target_state.position - *pursuer.position()).norm();
        let command = law.update(&engagement, time_step)?.acceleration;
        metrics.record(time, &engagement, &command)?;
        if (range > previous_range && range < 50.0) || range < 1e-3 {
            break;
        }
        previous_range = range;
        pursuer.step(&command, time_step)?;
    }
    Ok(metrics)
}

fn main() -> Result<(), Box<dyn Error>> {
    let _options = Options::from_env()?;
    let time_step = 0.005;
    let max_accel = 250.0;
    let maneuvering = ConstantAccelerationTarget::new(
        Vector2::new(5000.0, 0.0),
        Vector2::new(-100.0, 0.0),
        Vector2::new(0.0, 15.0),
    )?;
    let initial = HomingVehicle::new(Vector2::zeros(), Vector2::new(600.0, 0.0), max_accel, 0.25)?;

    println!("=== Maneuvering target (15 m/s^2 lateral, 0.25 s autopilot lag) ===");
    let mut tpn_vehicle = initial;
    let tpn = simulate(
        &mut TrueProportionalNavigation::new(4.0, max_accel)?,
        &mut tpn_vehicle,
        &maneuvering,
        time_step,
        10_000,
    )?;
    println!(
        "TPN      : miss = {:6.3} m, effort = {:9.1}, peak = {:5.1} m/s^2",
        tpn.miss_distance().unwrap_or(0.0),
        tpn.control_effort(),
        tpn.peak_acceleration()
    );

    let mut apn_true_vehicle = initial;
    let apn_true = simulate(
        &mut AugmentedProportionalNavigation::new(4.0, max_accel)?,
        &mut apn_true_vehicle,
        &maneuvering,
        time_step,
        10_000,
    )?;
    println!(
        "APN(True): miss = {:6.3} m, effort = {:9.1}, peak = {:5.1} m/s^2",
        apn_true.miss_distance().unwrap_or(0.0),
        apn_true.control_effort(),
        apn_true.peak_acceleration()
    );

    let mut apn_pure_vehicle = initial;
    let apn_pure = simulate(
        &mut AugmentedProportionalNavigation::with_base(4.0, max_accel, AugmentationBase::Pure)?,
        &mut apn_pure_vehicle,
        &maneuvering,
        time_step,
        10_000,
    )?;
    println!(
        "APN(Pure): miss = {:6.3} m, effort = {:9.1}, peak = {:5.1} m/s^2",
        apn_pure.miss_distance().unwrap_or(0.0),
        apn_pure.control_effort(),
        apn_pure.peak_acceleration()
    );

    println!("\n=== Terminal-angle guidance (stationary target, -y vertical dive) ===");
    let stationary = StationaryTarget::new(Vector2::new(2000.0, 0.0))?;
    let desired = Vector2::new(0.0, -1.0);
    let mut dive_vehicle = HomingVehicle::new(Vector2::zeros(), Vector2::new(200.0, 0.0), 200.0, 0.0)?;
    let dive = simulate(
        &mut TerminalAngleGuidance::new(desired, 200.0)?,
        &mut dive_vehicle,
        &stationary,
        time_step,
        10_000,
    )?;
    let impact_angle_error_deg = dive.closest_relative_velocity().map_or(0.0, |rel| {
        (-rel).normalize().dot(&desired).clamp(-1.0, 1.0).acos().to_degrees()
    });
    println!(
        "IACG     : miss = {:6.3} m, angle error = {:5.2} deg, effort = {:9.1}",
        dive.miss_distance().unwrap_or(0.0),
        impact_angle_error_deg,
        dive.control_effort()
    );
    require(
        apn_true.miss_distance().is_some_and(|miss| miss < 0.5) && apn_true.control_effort() < tpn.control_effort(),
        "APN(True) intercepts with lower control effort than TPN",
    )?;
    require(
        dive.miss_distance().is_some_and(|miss| miss < 1.0) && impact_angle_error_deg < 2.0,
        "terminal-angle guidance hits the target at the desired dive angle",
    )?;
    Ok(())
}
