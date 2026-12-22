//! Minimum-jerk and trapezoidal time scalings within the same limits.
//!
//! A time scaling $s(t)$ runs from 0 to 1, rest to rest. This example builds the fastest
//! minimum-jerk and trapezoidal scalings within a limit on $\dot{s}$ and one on $\ddot{s}$, and a
//! trapezoid whose limits leave no room to cruise, so it becomes a triangle.
//!
//! Run it with `cargo run -p orientate-examples --example time_scaling`. Add `-- --figure` to
//! redraw `docs/examples/figures/time_scaling.svg`. It fails if a scaling exceeds its limits.

use std::error::Error;

use orientate::GuidanceError;
use orientate::time_scaling::{MinimumJerk, TimeScaling, TimeScalingSample, Trapezoidal};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};

/// The limit on $\dot{s}$, in 1/s.
const MAX_RATE: f64 = 0.5;
/// The limit on $\ddot{s}$, in 1/s².
const MAX_ACCELERATION: f64 = 0.8;
/// A rate limit too high to reach before it is time to brake, in 1/s.
const UNREACHABLE_RATE: f64 = 2.0;

/// Samples a scaling every 5 ms over its duration.
fn sample<S: TimeScaling<Scalar = f64>>(scaling: &S) -> Result<Vec<(f64, TimeScalingSample<f64>)>, GuidanceError> {
    (0..=1000_u32)
        .map(|step| f64::from(step) * 0.005)
        .take_while(|time| *time < scaling.duration() + 0.005)
        .map(|time| Ok((time.min(scaling.duration()), scaling.sample(time)?)))
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;
    // --8<-- [start:scalings]
    let minimum_jerk = MinimumJerk::with_limits(MAX_RATE, MAX_ACCELERATION)?;
    let trapezoid = Trapezoidal::new(MAX_RATE, MAX_ACCELERATION)?;
    // The rate limit is out of reach, so this one accelerates, then brakes at once.
    let triangle = Trapezoidal::new(UNREACHABLE_RATE, MAX_ACCELERATION)?;

    let halfway = trapezoid.sample(trapezoid.duration() / 2.0)?;
    println!(
        "trapezoid at T/2: s = {:.3}, rate {:.3} 1/s",
        halfway.value, halfway.rate
    );
    // --8<-- [end:scalings]

    println!(
        "{:<14}{:>8}{:>12}{:>16}",
        "scaling", "T (s)", "peak rate", "peak accel."
    );
    for (name, duration, rate, acceleration) in [
        row("minimum jerk", &minimum_jerk),
        row("trapezoid", &trapezoid),
        row("triangle", &triangle),
    ] {
        println!("{name:<14}{duration:>8.3}{rate:>12.3}{acceleration:>16.3}");
    }

    let runs = [
        ("minimum jerk", Color::Blue, sample(&minimum_jerk)?),
        ("trapezoid", Color::Orange, sample(&trapezoid)?),
        ("triangle", Color::Green, sample(&triangle)?),
    ];
    if options.figure {
        let mut value = Figure::new("time (s)", "s").legend(Corner::LowerRight);
        let mut rate = Figure::new("time (s)", "rate (1/s)").dashed(
            "limit, first two",
            Color::Red,
            [(0.0, MAX_RATE), (minimum_jerk.duration(), MAX_RATE)],
        );
        let mut acceleration = Figure::new("time (s)", "acceleration (1/s²)");
        for bound in [MAX_ACCELERATION, -MAX_ACCELERATION] {
            acceleration = acceleration.dashed("", Color::Red, [(0.0, bound), (minimum_jerk.duration(), bound)]);
        }
        for (name, color, samples) in &runs {
            value = value.line(name, *color, samples.iter().map(|(time, sample)| (*time, sample.value)));
            rate = rate.line("", *color, samples.iter().map(|(time, sample)| (*time, sample.rate)));
            acceleration = acceleration.line(
                "",
                *color,
                samples.iter().map(|(time, sample)| (*time, sample.acceleration)),
            );
        }
        rate = rate.legend(Corner::UpperRight);
        println!(
            "wrote {}",
            save_panels("time_scaling", &[value, rate, acceleration])?.display()
        );
    }

    for (name, _, samples) in &runs {
        let within = samples.iter().all(|(_, sample)| {
            sample.rate <= UNREACHABLE_RATE.min(1.0) && sample.acceleration.abs() <= MAX_ACCELERATION * (1.0 + 1e-12)
        });
        require(within, &format!("the {name} scaling stays within its limits"))?;
    }
    require(
        minimum_jerk.peak_rate() <= MAX_RATE * (1.0 + 1e-12) && trapezoid.peak_rate() <= MAX_RATE,
        "both scalings stay within the reachable rate limit",
    )?;
    require(
        triangle.peak_rate() < UNREACHABLE_RATE,
        "the triangle peaks below its rate limit",
    )?;
    require(
        trapezoid.duration() < minimum_jerk.duration(),
        "the trapezoid is faster than minimum jerk within the same limits",
    )?;
    Ok(())
}

/// A scaling's line in the printed table: its name, duration and peaks.
fn row<S: TimeScaling<Scalar = f64>>(name: &'static str, scaling: &S) -> (&'static str, f64, f64, f64) {
    (
        name,
        scaling.duration(),
        scaling.peak_rate(),
        scaling.peak_acceleration(),
    )
}
