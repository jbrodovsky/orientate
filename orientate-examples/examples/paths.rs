//! Projecting a vehicle onto a line and an orbit, and limiting how fast the commanded course turns.
//!
//! The example prints the cross-track error of one vehicle against several paths, to show its
//! sign, then flies around a right-angled corner. The path course jumps by 90 degrees there, and a
//! `CourseRateLimiter` turns the jump into a turn at its limit.
//!
//! Run it with `cargo run -p orientate-examples --example paths`. Add `-- --figure` to redraw
//! `docs/examples/figures/paths.svg`. It fails if a sign is wrong or the limited course turns too
//! fast.

use std::error::Error;

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::path::{CourseRateLimiter, Line, LineOfSight, Orbit, PathState};
use orientate::vehicle::{Turn, VehicleState, wrap_angle};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.02;
/// The limit on the commanded course rate, in rad/s.
const MAX_COURSE_RATE: f64 = 0.3;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:projection]
    // 60 m along the first axis and 10 m to its positive side, moving along it at 5 m/s.
    let vehicle = VehicleState::new(Vector2::<f64>::new(60.0, 10.0), Vector2::new(5.0, 0.0));
    let line = Line::new(Vector2::zeros(), Vector2::new(100.0, 0.0))?;
    let reversed = Line::new(Vector2::new(100.0, 0.0), Vector2::zeros())?;
    let positive = Orbit::new(Vector2::zeros(), 50.0, Turn::Positive)?;
    let negative = Orbit::new(Vector2::zeros(), 50.0, Turn::Negative)?;

    let on_line = PathState::new(&vehicle, &line)?;
    let on_reversed = PathState::new(&vehicle, &reversed)?;
    let on_positive = PathState::new(&vehicle, &positive)?;
    let on_negative = PathState::new(&vehicle, &negative)?;
    // --8<-- [end:projection]
    println!("{:<18}{:>12}{:>18}", "path", "error (m)", "path course (deg)");
    for (name, state) in [
        ("line", &on_line),
        ("line, reversed", &on_reversed),
        ("positive orbit", &on_positive),
        ("negative orbit", &on_negative),
    ] {
        println!(
            "{name:<18}{:>12.3}{:>18.1}",
            state.cross_track_error(),
            state.path_course().to_degrees()
        );
    }

    // --8<-- [start:limiter]
    let corner = Vector2::new(60.0, 0.0);
    let legs = [
        Line::new(Vector2::zeros(), corner)?,
        Line::new(corner, Vector2::new(60.0, 60.0))?,
    ];
    let mut law = LineOfSight::new(10.0)?;
    let mut limiter = CourseRateLimiter::new(MAX_COURSE_RATE)?;
    // --8<-- [end:limiter]
    let autopilot = HeadingAutopilot::new(4.0)?;
    let still_air = Vector2::zeros();
    let mut vehicle = Unicycle::new(Vector2::zeros(), 0.0, 5.0, 1.0)?;
    let (mut raw_course, mut limited_course) = (Vec::new(), Vec::new());
    for step in 0..1200_u32 {
        let time = f64::from(step) * TIME_STEP;
        let [first, second] = &legs;
        let leg = if vehicle.position().x < corner.x && time < 12.0 {
            first
        } else {
            second
        };
        // --8<-- [start:limit]
        let state = PathState::new(&vehicle.vehicle_state(&still_air), leg)?;
        let raw = law.update(&state, TIME_STEP)?;
        let limited = limiter.update(&raw, TIME_STEP)?;
        // --8<-- [end:limit]
        raw_course.push((time, raw.course));
        limited_course.push((time, limited.course));
        let turn_rate = autopilot.turn_rate(&limited, vehicle.heading())?;
        vehicle.step(turn_rate, &still_air, TIME_STEP)?;
    }
    let fastest = |course: &[(f64, f64)]| {
        course
            .iter()
            .zip(course.iter().skip(1))
            .map(|((_, before), (_, after))| (wrap_angle(after - before) / TIME_STEP).abs())
            .fold(0.0, f64::max)
    };
    println!(
        "fastest course change: raw {:.1} rad/s, limited {:.3} rad/s",
        fastest(&raw_course),
        fastest(&limited_course)
    );

    if options.figure {
        let degrees = |course: &[(f64, f64)]| -> Vec<(f64, f64)> {
            course
                .iter()
                .map(|(time, course)| (*time, course.to_degrees()))
                .collect()
        };
        let course = Figure::new("time (s)", "commanded course (deg)")
            .legend(Corner::UpperLeft)
            .line("from the law", Color::Orange, degrees(&raw_course))
            .line("after the limiter", Color::Blue, degrees(&limited_course));
        println!("wrote {}", save_panels("paths", &[course])?.display());
    }

    require(
        on_line.cross_track_error() > 0.0 && on_reversed.cross_track_error() < 0.0,
        "the error's sign follows the direction of travel",
    )?;
    require(
        on_positive.cross_track_error() < 0.0 && on_negative.cross_track_error() > 0.0,
        "outside an orbit the error is negative if it turns positively",
    )?;
    require(
        fastest(&limited_course) <= MAX_COURSE_RATE * (1.0 + 1e-9) && fastest(&raw_course) > MAX_COURSE_RATE,
        "the limiter holds the course rate to its limit",
    )?;
    Ok(())
}
