//! Loitering for two turns: follow the orbit and let [`Loiter`] count.

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::Turn;
use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit, PathState, VectorField};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::{TIME_STEP, times};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:law]
    let orbit = Orbit::new(Vector2::new(60.0, 0.0), 40.0, Turn::Positive)?;
    let mut steering = VectorField::new(1.2, 0.08)?;
    let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(2.0))?;
    // --8<-- [end:law]

    let mut vehicle = Unicycle::new(Vector2::new(0.0, 30.0), 0.0, 10.0, 1.0)?;
    let autopilot = HeadingAutopilot::new(2.0)?;
    let still = Vector2::zeros();
    let mut turns = Vec::new();
    let mut ground_track = Vec::new();
    for time in times(200.0, TIME_STEP) {
        // --8<-- [start:step]
        let state = PathState::new(&vehicle.vehicle_state(&still), loiter.orbit())?;
        let setpoint = steering.update(&state, TIME_STEP)?;
        let progress = loiter.update(vehicle.position(), TIME_STEP)?;
        // --8<-- [end:step]
        turns.push((time, progress.turns));
        ground_track.push((vehicle.position().x, vehicle.position().y));
        if progress.complete {
            println!("{:.2} turns after {:.1} s", progress.turns, progress.elapsed);
            break;
        }
        vehicle.step(autopilot.turn_rate(&setpoint, vehicle.heading())?, &still, TIME_STEP)?;
    }
    if figure::requested() {
        Figure::new("x (m)", "y (m)")
            .plan_view()
            .line("ground track", Color::Blue, ground_track)
            .save("loiter_track")?;
        Figure::new("time (s)", "turns")
            .line("swept turns", Color::Blue, turns)
            .save("loiter_turns")?;
    }
    Ok(())
}
