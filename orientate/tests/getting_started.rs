//! The program shown on the user guide's "Getting started" page.
//!
//! `docs/getting-started.md` includes the region between the `--8<--` markers, so the page always
//! shows code that compiles and passes.

// --8<-- [start:program]
use nalgebra::Vector2;
use orientate::{Guidance, GuidanceError, LinearSegment, Reference, Sampler};

/// Moves two axes from rest to rest, and returns where they end.
fn run() -> Result<Vector2<f64>, GuidanceError> {
    // 1. Plan: the fastest move that keeps each axis within its speed and acceleration.
    let start = Vector2::new(0.0, 0.0);
    let goal = Vector2::new(2.0, -1.0);
    let max_velocity = Vector2::new(1.0, 0.8);
    let max_acceleration = Vector2::new(2.0, 1.5);
    let segment = LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration)?;

    // 2. Pick a law: a sampler plays the segment back in real time.
    let mut law = Sampler::new(segment);

    // 3. Run the loop. Each step returns a setpoint for the controller to track.
    let time_step = 0.01;
    let (mut position, mut velocity) = (start, Vector2::zeros());
    for step in 0..300 {
        let setpoint = law.update(&(), time_step)?;
        // Your controller: feedforward plus PD here.
        let acceleration =
            setpoint.acceleration + (setpoint.position - position) * 25.0 + (setpoint.velocity - velocity) * 10.0;
        // Your plant: a point mass here.
        velocity += acceleration * time_step;
        position += velocity * time_step;
        if step % 50 == 0 {
            println!("setpoint ({:.3}, {:.3})", setpoint.position.x, setpoint.position.y);
        }
    }
    println!("the move takes {:.2} s", segment.duration());
    println!("the axes end at ({:.3}, {:.3})", position.x, position.y);
    Ok(position)
}

fn main() -> Result<(), GuidanceError> {
    run()?;
    Ok(())
}
// --8<-- [end:program]

#[test]
fn the_axes_reach_the_goal() {
    main().unwrap();
    assert!((run().unwrap() - Vector2::new(2.0, -1.0)).norm() < 1e-3);
}
