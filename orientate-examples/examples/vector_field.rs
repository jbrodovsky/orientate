//! Vector field guidance onto a line: the field, and vehicles following it.
//!
//! The law assigns a course to every point of the plane. Far from the line the field crosses it at
//! the approach angle, and near it the field bends smoothly onto it.
//!
//! Run it with `cargo run -p orientate-examples --example vector_field`. Add `-- --figure` to
//! redraw `docs/examples/figures/vector_field.svg`. It fails if the field is steeper than the
//! approach angle or a vehicle does not settle on the line.

use std::error::Error;

use core::f64::consts::FRAC_PI_3;
use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::path::{Line, PathState, VectorField};
use orientate_examples::figure::{Color, Figure};
use orientate_examples::harness::{Options, follow, require};
use orientate_examples::vehicle::{ConstantDrift, Unicycle};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The approach angle far from the line, in radians.
const APPROACH_ANGLE: f64 = FRAC_PI_3;
/// The gain, in 1/m: the field has bent halfway onto the line at 1 / gain = 10 m.
const GAIN: f64 = 0.1;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:follow]
    let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(100.0, 0.0))?;
    let mut law = VectorField::new(APPROACH_ANGLE, GAIN)?;
    let still_air = ConstantDrift::new(Vector2::zeros())?;
    let mut runs = Vec::new();
    // Three starts: crossing toward the line, moving away from it, and on the other side.
    for (position, heading) in [
        (Vector2::new(0.0, 40.0), 0.0),
        (Vector2::new(30.0, 25.0), 1.5),
        (Vector2::new(0.0, -35.0), 0.0),
    ] {
        let mut vehicle = Unicycle::new(position, heading, 5.0, 1.0)?;
        runs.push(follow(&mut law, &line, &still_air, &mut vehicle, TIME_STEP, 6000)?);
    }
    // --8<-- [end:follow]

    // The field itself: the course the law commands at each point of a grid.
    let mut arrows = Vec::new();
    let mut steepest: f64 = 0.0;
    for column in 0..=16_u32 {
        for row in 0..=10_u32 {
            let point = Vector2::new(f64::from(column) * 10.0, f64::from(row) * 10.0 - 50.0);
            let vehicle = VehicleState::new(point, Vector2::new(5.0, 0.0));
            let course = law.update(&PathState::new(&vehicle, &line)?, TIME_STEP)?.course;
            steepest = steepest.max(course.abs());
            let tip = point + Vector2::new(course.cos(), course.sin()) * 6.0;
            let barb = |side: f64| tip - Vector2::new((course + side).cos(), (course + side).sin()) * 2.0;
            let (left, right) = (barb(0.5), barb(-0.5));
            arrows.push([point, tip, left, tip, right].map(|corner| (corner.x, corner.y)));
        }
    }
    println!(
        "steepest course 50 m off the line: {:.1} deg (approach angle {:.1} deg)",
        steepest.to_degrees(),
        APPROACH_ANGLE.to_degrees()
    );
    for (index, samples) in runs.iter().enumerate() {
        let last_error = samples.last().map_or(f64::NAN, |sample| sample.cross_track_error);
        println!("start {index}: {last_error:.4} m off the line after 60 s");
        require(last_error.abs() < 0.01, "every start settles on the line")?;
    }
    require(
        steepest < APPROACH_ANGLE,
        "the field is never steeper than the approach angle",
    )?;

    if options.figure {
        let mut plan = Figure::new("first axis (m)", "second axis (m)").equal_axes();
        for arrow in arrows {
            plan = plan.line("", Color::Grey, arrow);
        }
        plan = plan.dashed("", Color::Black, [(0.0, 0.0), (166.0, 0.0)]);
        for samples in &runs {
            let track = samples.iter().map(|sample| (sample.position.x, sample.position.y));
            plan = plan.line("", Color::Blue, track.take_while(|(along, _)| *along < 166.0));
        }
        println!("wrote {}", plan.save("vector_field")?.display());
    }
    Ok(())
}
