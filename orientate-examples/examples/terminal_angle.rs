//! Terminal-angle guidance steering a horizontal launch into three desired impact angles.
//!
//! Uses `TerminalAngleGuidance` (energy-optimal impact-angle control guidance, Ryoo, Cho and
//! Tahk, 2005) to hit a stationary target at 2000 m from a horizontal launch at $-30^\circ$,
//! $-60^\circ$ and $-90^\circ$ (vertical dive).
//!
//! Run it with `cargo run -p orientate-examples --example terminal_angle`. Add `-- --figure` to
//! redraw `docs/examples/figures/terminal_angle.svg`. It fails if any run misses the target or
//! misses its desired impact angle.

use std::error::Error;

use nalgebra::Vector2;
use orientate::vehicle::pronav::TerminalAngleGuidance;
use orientate::{Guidance, GuidanceError};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::homing::{HomingVehicle, StationaryTarget, TargetModel};
use orientate_examples::metrics::MissDistanceMetrics;

/// The simulation time step, in seconds.
const TIME_STEP: f64 = 0.005;
/// Maximum commanded acceleration, in m/s^2.
const MAX_ACCEL: f64 = 200.0;

/// Recorded intercept for one desired impact angle.
struct AngleRun {
    /// Label for tables and legends.
    label: String,
    /// Target impact angle in degrees.
    angle_deg: f64,
    /// Recorded miss distance, in meters.
    miss: f64,
    /// Terminal impact-angle error, in degrees.
    angle_error_deg: f64,
    /// Integrated squared acceleration effort, in m^2/s^3.
    effort: f64,
    /// Pursuer `(x, y)` trajectory, in meters.
    track: Vec<(f64, f64)>,
    /// Commanded acceleration norm `(time, |a_c|)`.
    command_norm: Vec<(f64, f64)>,
}

/// Runs one terminal-angle intercept against a stationary target.
fn run_angle(angle_deg: f64, target: &StationaryTarget<f64, 2>) -> Result<AngleRun, GuidanceError> {
    // --8<-- [start:intercept]
    let radians = angle_deg.to_radians();
    let desired = Vector2::new(radians.cos(), radians.sin());
    let mut law = TerminalAngleGuidance::new(desired, MAX_ACCEL)?;
    let mut pursuer = HomingVehicle::new(Vector2::zeros(), Vector2::new(200.0, 0.0), MAX_ACCEL, 0.0)?;
    // --8<-- [end:intercept]

    let mut metrics = MissDistanceMetrics::new();
    let mut track = Vec::new();
    let mut command_norm = Vec::new();
    let mut previous_range = f64::INFINITY;
    for step in 0..10_000_u32 {
        let time = f64::from(step) * TIME_STEP;
        let (target_state, target_acceleration) = target.state(time)?;
        let engagement = pursuer.engagement(&target_state, &target_acceleration);
        let range = (target_state.position - *pursuer.position()).norm();
        let command = law.update(&engagement, TIME_STEP)?.acceleration;
        metrics.record(time, &engagement, &command)?;
        track.push((pursuer.position().x, pursuer.position().y));
        if (range > previous_range && range < 50.0) || range < 1e-3 {
            break;
        }
        if range > 1.0 {
            command_norm.push((time, command.norm()));
        }
        previous_range = range;
        pursuer.step(&command, TIME_STEP)?;
    }

    let miss = metrics.miss_distance().unwrap_or(f64::INFINITY);
    let angle_error_deg = metrics.closest_relative_velocity().map_or(f64::INFINITY, |rel| {
        (-rel).normalize().dot(&desired).clamp(-1.0, 1.0).acos().to_degrees()
    });
    Ok(AngleRun {
        label: format!("{angle_deg:.0} deg"),
        angle_deg,
        miss,
        angle_error_deg,
        effort: metrics.control_effort(),
        track,
        command_norm,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    let target = StationaryTarget::new(Vector2::new(2000.0, 0.0))?;

    let runs = [
        run_angle(-30.0, &target)?,
        run_angle(-60.0, &target)?,
        run_angle(-90.0, &target)?,
    ];

    println!(
        "{:>14}{:>12}{:>18}{:>18}",
        "target angle", "miss (m)", "angle error (deg)", "effort (m^2/s^3)"
    );
    for run in &runs {
        println!(
            "{:>10.0} deg{:>12.3}{:>18.2}{:>18.1}",
            run.angle_deg, run.miss, run.angle_error_deg, run.effort
        );
    }

    if options.figure {
        let mut trajectory = Figure::new("downrange (m)", "altitude (m)")
            .legend(Corner::UpperLeft)
            .dots("target", Color::Black, [(2000.0, 0.0)]);
        let mut accel = Figure::new("time (s)", "commanded |a_c| (m/s^2)").legend(Corner::UpperRight);
        for (run, color) in runs.iter().zip([Color::Blue, Color::Orange, Color::Green]) {
            trajectory = trajectory.line(&run.label, color, run.track.iter().copied());
            accel = accel.line(&run.label, color, run.command_norm.iter().copied());
        }
        println!(
            "wrote {}",
            save_panels("terminal_angle", &[trajectory, accel])?.display()
        );
    }

    for run in &runs {
        require(run.miss < 1.0, "terminal-angle guidance intercepts within 1 m")?;
        require(
            run.angle_error_deg < 2.0,
            "terminal impact angle matches desired direction within 2 deg",
        )?;
    }
    let [shallow, mid, vertical] = &runs;
    require(
        shallow.effort < mid.effort && mid.effort < vertical.effort,
        "steeper terminal impact angles require more control effort",
    )?;
    Ok(())
}
