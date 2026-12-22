//! Pure pursuit onto an orbit, with two lookahead distances.

use nalgebra::Vector2;
use orientate::vehicle::Turn;
use orientate::vehicle::path::{Orbit, PurePursuit};
use orientate_examples::figure::{self, Color, Figure};
use orientate_examples::flight::{Scenario, errors, follow_path, track};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:law]
    let orbit = Orbit::new(Vector2::new(60.0, 0.0), 40.0, Turn::Positive)?;
    let mut law = PurePursuit::new(15.0)?;
    let flight = follow_path(&mut law, &orbit, &Scenario::new(40.0))?;
    // --8<-- [end:law]

    let far = follow_path(&mut PurePursuit::new(35.0)?, &orbit, &Scenario::new(40.0))?;
    let last = flight.last().map_or(f64::NAN, |sample| sample.cross_track_error);
    println!("cross-track error after 40 s with a 15 m lookahead: {last:.3} m");
    if figure::requested() {
        let circle = (0..=100_u32).map(|index| {
            let angle = core::f64::consts::TAU * f64::from(index) / 100.0;
            (60.0 + 40.0 * angle.cos(), 40.0 * angle.sin())
        });
        Figure::new("x (m)", "y (m)")
            .plan_view()
            .line("orbit", Color::Black, circle)
            .line("15 m", Color::Blue, track(&flight))
            .line("35 m", Color::Orange, track(&far))
            .save("pursuit_track")?;
        Figure::new("time (s)", "cross-track error (m)")
            .line("15 m", Color::Blue, errors(&flight))
            .line("35 m", Color::Orange, errors(&far))
            .save("pursuit_error")?;
    }
    Ok(())
}
