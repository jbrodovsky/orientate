//! A sequencer walking four waypoints, with and without the leg-plane switching rule.

use nalgebra::Vector2;
use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::times;
use orientate_examples::plant::DoubleIntegrator;

/// The control step, in seconds.
const TIME_STEP: f64 = 0.02;
/// The longest run, in seconds.
const TIME_LIMIT: f64 = 120.0;
/// A push the tracker does not know about, in m/s²: forward and to one side of every leg, so
/// the plant settles beyond and beside its target.
const DISTURBANCE: f64 = 1.5;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:mission]
    let corners = [(40.0, 0.0), (40.0, 30.0), (0.0, 30.0), (0.0, 0.0)];
    let mut mission = Mission::<Vector2<f64>, 8>::new();
    for (x, y) in corners {
        mission.push(Waypoint::new(Vector2::new(x, y), 1.0)?)?;
    }
    // --8<-- [end:mission]

    let strict = fly(&mission, SwitchingRule::AcceptanceRadius)?;
    let lenient = fly(&mission, SwitchingRule::AcceptanceRadiusOrLegPlane)?;
    for (name, run) in [("radius only", &strict), ("radius or leg plane", &lenient)] {
        println!("{name}: completed = {}, after {:.1} s", run.completed, run.duration);
    }
    if figure::requested() {
        let waypoints = core::iter::once((0.0, 0.0)).chain(corners);
        Figure::new("x (m)", "y (m)")
            .plan_view()
            .line("legs", Color::Grey, waypoints)
            .line("radius only", Color::Orange, strict.track)
            .line("radius or leg plane", Color::Blue, lenient.track)
            .save("mission_track")?;
    }
    Ok(())
}

/// What one run did.
struct Run {
    /// Where the plant went.
    track: Vec<(f64, f64)>,
    /// Whether every waypoint was reached.
    completed: bool,
    /// How long it ran, in seconds.
    duration: f64,
}

/// Drives a disturbed double integrator at the sequencer's target.
fn fly(mission: &Mission<Vector2<f64>, 8>, rule: SwitchingRule) -> Result<Run, GuidanceError> {
    let mut sequencer = Sequencer::new(*mission, rule)?;
    let mut plant = DoubleIntegrator::builder(Vector2::zeros()).max_velocity(5.0).build()?;
    let mut track = Vec::new();
    let mut duration = 0.0;
    for time in times(TIME_LIMIT, TIME_STEP) {
        if sequencer.is_complete() {
            break;
        }
        // --8<-- [start:step]
        let progress = sequencer.update(plant.position(), TIME_STEP)?;
        let offset = progress.target() - plant.position();
        // --8<-- [end:step]
        let acceleration = offset * 0.8 - plant.velocity() * 1.6 + disturbance(&progress);
        plant.step(&acceleration, TIME_STEP)?;
        track.push((plant.position().x, plant.position().y));
        duration = time + TIME_STEP;
    }
    Ok(Run {
        track,
        completed: sequencer.is_complete(),
        duration,
    })
}

/// The push along the current leg and to its side.
fn disturbance(progress: &Progress<Vector2<f64>>) -> Vector2<f64> {
    let Progress::Moving { start, waypoint, .. } = progress else {
        return Vector2::zeros();
    };
    let along = (waypoint.configuration() - start)
        .try_normalize(0.0)
        .unwrap_or_default();
    (along + Vector2::new(-along.y, along.x)) * DISTURBANCE
}
