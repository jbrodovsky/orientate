//! Pure, true and augmented proportional navigation against steady and maneuvering targets.
//!
//! Compares `PureProportionalNavigation`, `TrueProportionalNavigation` and
//! `AugmentedProportionalNavigation` (`True` and `Pure` bases) on a crossing constant-velocity
//! target and on a 15 m/s^2 maneuvering target with a 0.25 s autopilot lag.
//!
//! Run it with `cargo run -p orientate-examples --example pronav`. Add `-- --figure` to redraw
//! `docs/examples/figures/pronav.svg`. It fails if PN misses the non-maneuvering target or if APN
//! fails to improve on TPN against the maneuvering target.

use std::error::Error;

use nalgebra::Vector2;
use orientate::vehicle::pronav::{
    AccelerationSetpoint, AugmentationBase, AugmentedProportionalNavigation, Engagement, PureProportionalNavigation,
    TrueProportionalNavigation,
};
use orientate::{Guidance, GuidanceError};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::homing::{ConstantAccelerationTarget, ConstantVelocityTarget, HomingVehicle, TargetModel};
use orientate_examples::metrics::MissDistanceMetrics;

/// The simulation time step, in seconds.
const TIME_STEP: f64 = 0.005;
/// Navigation constant $N$.
const NAV_CONSTANT: f64 = 4.0;
/// Maximum interceptor acceleration, in m/s^2.
const MAX_ACCEL: f64 = 250.0;

/// Recorded trajectory and metrics from one homing run.
struct InterceptRun {
    /// Metrics recorded over the engagement.
    metrics: MissDistanceMetrics<f64, 2>,
    /// Pursuer `(x, y)` track, in meters.
    pursuer_track: Vec<(f64, f64)>,
    /// Target `(x, y)` track, in meters.
    target_track: Vec<(f64, f64)>,
    /// Pursuer achieved acceleration norm `(time, |a|)` over the run.
    accel_norm: Vec<(f64, f64)>,
}

/// Simulates one homing engagement until closest approach or intercept.
fn simulate<G, M>(
    law: &mut G,
    pursuer: &mut HomingVehicle<f64, 2>,
    target: &M,
    max_steps: u32,
) -> Result<InterceptRun, GuidanceError>
where
    G: Guidance<Scalar = f64, State = Engagement<f64, 2>, Setpoint = AccelerationSetpoint<f64, 2>>,
    M: TargetModel<2, Scalar = f64>,
{
    let mut metrics = MissDistanceMetrics::new();
    let mut pursuer_track = Vec::new();
    let mut target_track = Vec::new();
    let mut accel_norm = Vec::new();
    let mut previous_range = f64::INFINITY;
    for step in 0..max_steps {
        let time = f64::from(step) * TIME_STEP;
        let (target_state, target_acceleration) = target.state(time)?;
        let engagement = pursuer.engagement(&target_state, &target_acceleration);
        let range = (target_state.position - *pursuer.position()).norm();
        let command = law.update(&engagement, TIME_STEP)?.acceleration;
        metrics.record(time, &engagement, &command)?;
        pursuer_track.push((pursuer.position().x, pursuer.position().y));
        target_track.push((target_state.position.x, target_state.position.y));
        accel_norm.push((time, pursuer.acceleration().norm()));
        if (range > previous_range && range < 50.0) || range < 1e-3 {
            break;
        }
        previous_range = range;
        pursuer.step(&command, TIME_STEP)?;
    }
    Ok(InterceptRun {
        metrics,
        pursuer_track,
        target_track,
        accel_norm,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;

    // Non-maneuvering crossing target: both PPN and TPN achieve near-zero miss.
    let steady_target = ConstantVelocityTarget::new(Vector2::new(3000.0, 800.0), Vector2::new(-150.0, 0.0))?;
    let steady_pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(400.0, 0.0), MAX_ACCEL, 0.0)?;
    let mut ppn_steady_vehicle = steady_pursuer;
    let ppn_steady = simulate(
        &mut PureProportionalNavigation::new(NAV_CONSTANT, MAX_ACCEL)?,
        &mut ppn_steady_vehicle,
        &steady_target,
        10_000,
    )?;
    let mut tpn_steady_vehicle = steady_pursuer;
    let tpn_steady = simulate(
        &mut TrueProportionalNavigation::new(NAV_CONSTANT, MAX_ACCEL)?,
        &mut tpn_steady_vehicle,
        &steady_target,
        10_000,
    )?;

    // Maneuvering target (15 m/s^2 lateral) with 0.25 s autopilot lag.
    // --8<-- [start:laws]
    let maneuvering = ConstantAccelerationTarget::new(
        Vector2::new(5000.0, 0.0),
        Vector2::new(-100.0, 0.0),
        Vector2::new(0.0, 15.0),
    )?;
    let initial = HomingVehicle::new(Vector2::zeros(), Vector2::new(600.0, 0.0), MAX_ACCEL, 0.25)?;

    let mut ppn = PureProportionalNavigation::new(NAV_CONSTANT, MAX_ACCEL)?;
    let mut tpn = TrueProportionalNavigation::new(NAV_CONSTANT, MAX_ACCEL)?;
    let mut apn_true = AugmentedProportionalNavigation::new(NAV_CONSTANT, MAX_ACCEL)?;
    let mut apn_pure = AugmentedProportionalNavigation::with_base(NAV_CONSTANT, MAX_ACCEL, AugmentationBase::Pure)?;
    // --8<-- [end:laws]

    let mut ppn_vehicle = initial;
    let ppn_run = simulate(&mut ppn, &mut ppn_vehicle, &maneuvering, 10_000)?;
    let mut tpn_vehicle = initial;
    let tpn_run = simulate(&mut tpn, &mut tpn_vehicle, &maneuvering, 10_000)?;
    let mut apn_true_vehicle = initial;
    let apn_true_run = simulate(&mut apn_true, &mut apn_true_vehicle, &maneuvering, 10_000)?;
    let mut apn_pure_vehicle = initial;
    let apn_pure_run = simulate(&mut apn_pure, &mut apn_pure_vehicle, &maneuvering, 10_000)?;

    let ppn_steady_miss = ppn_steady.metrics.miss_distance().ok_or("no samples recorded")?;
    let tpn_steady_miss = tpn_steady.metrics.miss_distance().ok_or("no samples recorded")?;
    let ppn_miss = ppn_run.metrics.miss_distance().ok_or("no samples recorded")?;
    let tpn_miss = tpn_run.metrics.miss_distance().ok_or("no samples recorded")?;
    let apn_true_miss = apn_true_run.metrics.miss_distance().ok_or("no samples recorded")?;
    let apn_pure_miss = apn_pure_run.metrics.miss_distance().ok_or("no samples recorded")?;

    println!("non-maneuvering target: PPN miss {ppn_steady_miss:.3} m, TPN miss {tpn_steady_miss:.3} m");
    println!(
        "{:<12}{:>12}{:>19}{:>21}",
        "law", "miss (m)", "effort (m^2/s^3)", "peak |a_c| (m/s^2)"
    );
    for (name, run, miss) in [
        ("PPN", &ppn_run, ppn_miss),
        ("TPN", &tpn_run, tpn_miss),
        ("APN(True)", &apn_true_run, apn_true_miss),
        ("APN(Pure)", &apn_pure_run, apn_pure_miss),
    ] {
        println!(
            "{name:<12}{miss:>12.3}{:>19.1}{:>21.1}",
            run.metrics.control_effort(),
            run.metrics.peak_acceleration(),
        );
    }

    if options.figure {
        let geometry = Figure::new("downrange (m)", "crossrange (m)")
            .legend(Corner::UpperLeft)
            .dashed("target", Color::Grey, tpn_run.target_track)
            .line("PPN", Color::Orange, ppn_run.pursuer_track)
            .line("TPN", Color::Blue, tpn_run.pursuer_track)
            .line("APN(True)", Color::Green, apn_true_run.pursuer_track)
            .line("APN(Pure)", Color::Purple, apn_pure_run.pursuer_track);
        let accel = Figure::new("time (s)", "pursuer |a| (m/s^2)")
            .legend(Corner::MiddleRight)
            .line("PPN", Color::Orange, ppn_run.accel_norm)
            .line("TPN", Color::Blue, tpn_run.accel_norm)
            .line("APN(True)", Color::Green, apn_true_run.accel_norm)
            .line("APN(Pure)", Color::Purple, apn_pure_run.accel_norm);
        println!("wrote {}", save_panels("pronav", &[geometry, accel])?.display());
    }

    require(ppn_steady_miss < 0.5, "PPN intercepts the non-maneuvering target")?;
    require(tpn_steady_miss < 0.5, "TPN intercepts the non-maneuvering target")?;
    require(apn_true_miss < 0.5, "APN(True) intercepts the maneuvering target")?;
    require(apn_pure_miss < 0.5, "APN(Pure) intercepts the maneuvering target")?;
    require(
        apn_true_run.metrics.control_effort() < 0.5 * tpn_run.metrics.control_effort(),
        "APN(True) cuts control effort by more than half compared to TPN",
    )?;
    require(
        apn_pure_run.metrics.control_effort() < 0.5 * ppn_run.metrics.control_effort(),
        "APN(Pure) cuts control effort by more than half compared to PPN",
    )?;
    Ok(())
}
