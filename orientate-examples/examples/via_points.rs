//! Cubic and quintic interpolation through the same via points.

use nalgebra::Vector1;
use orientate::{GuidanceError, Interpolation, Reference, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
use orientate_examples::figure::{self, Color, Figure};

/// Points per curve.
const SAMPLES: u32 = 400;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:via]
    // (time, position, velocity) of each via point; accelerations are zero.
    let knots = [(0.0_f64, 0.0, 0.0), (1.0, 1.0, 0.5), (2.5, 1.2, -0.5), (4.0, 0.0, 0.0)];
    let mut trajectory = Trajectory::<Vector1<f64>, 8>::new();
    for (time, position, velocity) in knots {
        let setpoint = Setpoint::new(Vector1::new(position), Vector1::new(velocity), Vector1::zeros());
        trajectory.push(TrajectoryPoint::new(time, setpoint))?;
    }
    let cubic = ViaPoints::new(trajectory, Interpolation::Cubic)?;
    let quintic = ViaPoints::new(trajectory, Interpolation::Quintic)?;
    // --8<-- [end:via]

    println!("duration: {:.1} s", cubic.duration());
    if figure::requested() {
        let cubic = curve(&cubic)?;
        let quintic = curve(&quintic)?;
        plot("position", "via_position", &cubic, &quintic, |sp| sp.position.x)?;
        plot("velocity", "via_velocity", &cubic, &quintic, |sp| sp.velocity.x)?;
        plot("acceleration", "via_acceleration", &cubic, &quintic, |sp| {
            sp.acceleration.x
        })?;
    }
    Ok(())
}

/// A sampled reference: each time with its setpoint.
type Run = Vec<(f64, Setpoint<Vector1<f64>>)>;

/// Samples a reference over its whole duration.
fn curve(reference: &impl Reference<Scalar = f64, Setpoint = Setpoint<Vector1<f64>>>) -> Result<Run, GuidanceError> {
    (0..=SAMPLES)
        .map(|index| {
            let time = reference.duration() * f64::from(index) / f64::from(SAMPLES);
            Ok((time, reference.sample(time)?))
        })
        .collect()
}

/// Draws one quantity of both interpolations.
fn plot(
    label: &str,
    name: &str,
    cubic: &Run,
    quintic: &Run,
    quantity: fn(&Setpoint<Vector1<f64>>) -> f64,
) -> std::io::Result<()> {
    Figure::new("time (s)", label)
        .line(
            "cubic",
            Color::Orange,
            cubic.iter().map(|(time, sp)| (*time, quantity(sp))),
        )
        .line(
            "quintic",
            Color::Blue,
            quintic.iter().map(|(time, sp)| (*time, quantity(sp))),
        )
        .save(name)?;
    Ok(())
}
