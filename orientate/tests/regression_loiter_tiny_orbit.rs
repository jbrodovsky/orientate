//! Regression test for <https://github.com/jbrodovsky/orientate/issues/83>.

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::Turn;
use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit};

#[test]
fn turns_are_counted_on_a_tiny_orbit() {
    for radius in [1e-25_f32, 1e-37] {
        let orbit = Orbit::new(Vector2::zeros(), radius, Turn::Positive).unwrap();
        let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(1.0)).unwrap();
        let mut progress = loiter.update(&Vector2::new(radius, 0.0), 1.0).unwrap();
        for step in 1..=40_u16 {
            let angle = f32::from(step) * 0.2;
            let position = Vector2::new(angle.cos(), angle.sin()) * radius;
            progress = loiter.update(&position, 1.0).unwrap();
        }
        assert!(progress.complete, "radius {radius}: {progress:?}");
    }
}
