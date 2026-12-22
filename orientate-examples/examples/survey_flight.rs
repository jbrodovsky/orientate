//! A survey flight in gusting wind: a sequencer walks the legs, line-of-sight flies each one, a
//! course-rate limiter smooths the corners, and the vehicle loiters at the end.

use nalgebra::Vector2;
use orientate::vehicle::Turn;
use orientate::vehicle::path::{
    CourseRateLimiter, IntegralLineOfSight, Line, Loiter, LoiterLimit, Orbit, PathState, VectorField,
};
use orientate::{Guidance, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::vehicle::{Drift, GustingDrift, HeadingAutopilot, Unicycle};

/// The control step, in seconds.
const TIME_STEP: f64 = 0.05;
/// The lanes of the survey, in metres.
const CORNERS: [(f64, f64); 6] = [
    (200.0, 0.0),
    (200.0, 60.0),
    (0.0, 60.0),
    (0.0, 120.0),
    (200.0, 120.0),
    (200.0, 180.0),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:plan]
    let mut mission = Mission::<Vector2<f64>, 16>::new();
    for (x, y) in CORNERS {
        mission.push(Waypoint::new(Vector2::new(x, y), 12.0)?)?;
    }
    let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane)?;
    let mut steering = IntegralLineOfSight::new(20.0, 0.5)?;
    let mut limiter = CourseRateLimiter::new(0.8)?;
    // --8<-- [end:plan]

    let wind = GustingDrift::new(Vector2::new(0.5, 1.5), Vector2::new(0.5, 1.0), 20.0)?;
    let mut vehicle = Unicycle::new(Vector2::zeros(), 0.0, 12.0, 0.9)?;
    let autopilot = HeadingAutopilot::new(2.0)?;
    let mut ground_track = Vec::new();
    let mut errors = Vec::new();
    let mut leg_index = 0;
    let mut time = 0.0;
    for step in 0..8000_u32 {
        time = f64::from(step) * TIME_STEP;
        // --8<-- [start:legs]
        let progress = sequencer.update(vehicle.position(), TIME_STEP)?;
        let Progress::Moving { index, start, waypoint } = progress else {
            break;
        };
        if index != leg_index {
            // A new leg has its own cross-track integral.
            steering.reset();
            leg_index = index;
        }
        let leg = Line::new(start, *waypoint.configuration())?;
        let drift = wind.velocity(time)?;
        let state = PathState::new(&vehicle.vehicle_state(&drift), &leg)?;
        let raw = steering.update(&state, TIME_STEP)?;
        let setpoint = limiter.update(&raw, TIME_STEP)?;
        // --8<-- [end:legs]
        errors.push((time, state.cross_track_error()));
        ground_track.push((vehicle.position().x, vehicle.position().y));
        vehicle.step(autopilot.turn_rate(&setpoint, vehicle.heading())?, &drift, TIME_STEP)?;
    }
    println!(
        "survey flown in {time:.1} s, mission complete: {}",
        sequencer.is_complete()
    );

    // --8<-- [start:loiter]
    let orbit = Orbit::new(Vector2::new(160.0, 220.0), 40.0, Turn::Positive)?;
    let mut field = VectorField::new(1.2, 0.08)?;
    let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(2.0))?;
    // --8<-- [end:loiter]
    let loiter_start = time;
    for step in 0..4000_u32 {
        time = loiter_start + f64::from(step) * TIME_STEP;
        if loiter.update(vehicle.position(), TIME_STEP)?.complete {
            break;
        }
        let drift = wind.velocity(time)?;
        let state = PathState::new(&vehicle.vehicle_state(&drift), loiter.orbit())?;
        let setpoint = field.update(&state, TIME_STEP)?;
        let course = state.vehicle().course().unwrap_or_else(|| vehicle.heading());
        ground_track.push((vehicle.position().x, vehicle.position().y));
        vehicle.step(autopilot.turn_rate(&setpoint, course)?, &drift, TIME_STEP)?;
    }
    println!("loiter finished at {time:.1} s");
    if figure::requested() {
        let legs = core::iter::once((0.0, 0.0)).chain(CORNERS);
        Figure::new("x (m)", "y (m)")
            .plan_view()
            .line("survey legs", Color::Grey, legs)
            .line("ground track", Color::Blue, ground_track)
            .save("survey_track")?;
        Figure::new("time (s)", "cross-track error (m)")
            .line("to the current leg", Color::Blue, errors)
            .save("survey_error")?;
    }
    Ok(())
}
