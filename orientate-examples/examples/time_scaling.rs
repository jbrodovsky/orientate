//! Minimum-jerk and trapezoidal time scalings under the same limits.

use orientate::GuidanceError;
use orientate::time_scaling::{MinimumJerk, TimeScaling, TimeScalingSample, Trapezoidal};
use orientate_examples::figure::{self, Color, Figure};

/// Points per curve.
const SAMPLES: u32 = 300;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:scalings]
    // Limits on the path parameter s, which runs from 0 to 1.
    let (max_rate, max_acceleration) = (0.5, 0.5);
    let minimum_jerk = MinimumJerk::<f64>::with_limits(max_rate, max_acceleration)?;
    let trapezoidal = Trapezoidal::<f64>::new(max_rate, max_acceleration)?;
    // --8<-- [end:scalings]

    println!(
        "duration: minimum jerk {:.3} s, trapezoidal {:.3} s",
        minimum_jerk.duration(),
        trapezoidal.duration()
    );
    if figure::requested() {
        let end = minimum_jerk.duration().max(trapezoidal.duration());
        let smooth = curve(&minimum_jerk, end)?;
        let bang = curve(&trapezoidal, end)?;
        plot("s", "time_scaling_value", &smooth, &bang, |sample| sample.value)?;
        plot("ds/dt (1/s)", "time_scaling_rate", &smooth, &bang, |sample| sample.rate)?;
        plot(
            "d²s/dt² (1/s²)",
            "time_scaling_acceleration",
            &smooth,
            &bang,
            |sample| sample.acceleration,
        )?;
    }
    Ok(())
}

/// Samples a scaling from 0 to `end` seconds.
fn curve(
    scaling: &impl TimeScaling<Scalar = f64>,
    end: f64,
) -> Result<Vec<(f64, TimeScalingSample<f64>)>, GuidanceError> {
    (0..=SAMPLES)
        .map(|index| {
            let time = end * f64::from(index) / f64::from(SAMPLES);
            Ok((time, scaling.sample(time)?))
        })
        .collect()
}

/// Draws one quantity of both scalings.
fn plot(
    label: &str,
    name: &str,
    smooth: &[(f64, TimeScalingSample<f64>)],
    bang: &[(f64, TimeScalingSample<f64>)],
    quantity: fn(&TimeScalingSample<f64>) -> f64,
) -> std::io::Result<()> {
    Figure::new("time (s)", label)
        .line(
            "minimum jerk",
            Color::Blue,
            smooth.iter().map(|(time, sample)| (*time, quantity(sample))),
        )
        .line(
            "trapezoidal",
            Color::Orange,
            bang.iter().map(|(time, sample)| (*time, quantity(sample))),
        )
        .save(name)?;
    Ok(())
}
