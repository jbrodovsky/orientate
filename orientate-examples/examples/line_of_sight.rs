//! Line-of-sight guidance onto a straight line, with three lookahead distances.

use nalgebra::Vector2;
use orientate::vehicle::path::{Line, LineOfSight};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::{Scenario, errors, follow_path, track};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:law]
    let line = Line::new(Vector2::zeros(), Vector2::new(100.0, 0.0))?;
    let mut law = LineOfSight::new(20.0)?;
    let flight = follow_path(&mut law, &line, &Scenario::new(15.0))?;
    // --8<-- [end:law]

    let tight = follow_path(&mut LineOfSight::new(8.0)?, &line, &Scenario::new(15.0))?;
    let loose = follow_path(&mut LineOfSight::new(50.0)?, &line, &Scenario::new(15.0))?;
    let last = flight.last().map_or(f64::NAN, |sample| sample.cross_track_error);
    println!("cross-track error after 15 s with a 20 m lookahead: {last:.3} m");
    if figure::requested() {
        let runs = [
            ("8 m", Color::Orange, &tight),
            ("20 m", Color::Blue, &flight),
            ("50 m", Color::Green, &loose),
        ];
        let mut plan = Figure::new("x (m)", "y (m)")
            .plan_view()
            .line("path", Color::Black, [(0.0, 0.0), (140.0, 0.0)]);
        let mut error = Figure::new("time (s)", "cross-track error (m)");
        for (label, color, run) in runs {
            plan = plan.line(label, color, track(run));
            error = error.line(label, color, errors(run));
        }
        plan.save("los_track")?;
        error.save("los_error")?;
    }
    Ok(())
}
