//! Vector-field path following onto a line from several starts.

use nalgebra::Vector2;
use orientate::vehicle::path::{Line, VectorField};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::{Sample, Scenario, follow_path, track};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:law]
    let line = Line::new(Vector2::zeros(), Vector2::new(100.0, 0.0))?;
    // Approach at up to 1.2 rad far from the path; `gain` sets how close "far" is.
    let mut law = VectorField::new(1.2, 0.08)?;
    let flight = follow_path(&mut law, &line, &Scenario::new(15.0))?;
    // --8<-- [end:law]

    let last = flight.last().map_or(f64::NAN, |sample| sample.cross_track_error);
    println!("cross-track error after 15 s: {last:.3} m");
    if figure::requested() {
        let mut plan = Figure::new("x (m)", "y (m)")
            .plan_view()
            .line("path", Color::Black, [(0.0, 0.0), (140.0, 0.0)])
            .line("from 30 m", Color::Blue, track(&flight));
        for (label, color, offset) in [("from 60 m", Color::Orange, 60.0), ("from -45 m", Color::Green, -45.0)] {
            plan = plan.line(label, color, track(&run_from(&line, offset)?));
        }
        plan.save("vector_field_track")?;
    }
    Ok(())
}

/// The same law, started `offset` metres to the side.
fn run_from(line: &Line<f64>, offset: f64) -> Result<Vec<Sample>, orientate::GuidanceError> {
    let mut scenario = Scenario::new(15.0);
    scenario.start = Vector2::new(0.0, offset);
    follow_path(&mut VectorField::new(1.2, 0.08)?, line, &scenario)
}
