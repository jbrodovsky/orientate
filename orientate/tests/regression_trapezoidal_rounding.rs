//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/77>.

use nalgebra::Vector1;
use orientate::time_scaling::{TimeScaling, Trapezoidal};
use orientate::{LinearSegment, Reference};

#[test]
fn a_segment_keeps_its_velocity_limit_at_the_end_of_a_long_cruise() {
    let segment = LinearSegment::trapezoidal(
        Vector1::new(0.0_f32),
        Vector1::new(1000.0_f32),
        Vector1::new(1.0_f32),
        Vector1::new(60_000.0_f32),
    )
    .unwrap();
    let mut last_position = 0.0;
    for time in [999.999_f32, 999.999_94, 1_000.0, 1_000.000_06] {
        let sample = segment.sample(time).unwrap();
        assert!(sample.velocity.x <= 1.0 + 1e-5, "{}", sample.velocity.x);
        assert!(sample.position.x >= last_position, "moved backward at {time}");
        last_position = sample.position.x;
    }
}

#[test]
fn samples_stay_within_the_peak_rate_and_never_step_back() {
    let cruise_time = 1.5 * 9_007_199_254_740_992.0_f64;
    let max_rate = 1.0 / cruise_time;
    let scaling = Trapezoidal::new(max_rate, max_rate / 0.6).unwrap();
    let end = scaling.duration();
    let mut time = end;
    for _ in 0..8 {
        time = time.next_down();
    }
    let mut last_value = 0.0;
    // The last nine representable times, `end` included.
    for _ in 0..9 {
        let sample = scaling.sample(time).unwrap();
        assert!(sample.rate <= scaling.peak_rate() * (1.0 + 1e-9), "{}", sample.rate);
        assert!(sample.value >= last_value && sample.value <= 1.0);
        last_value = sample.value;
        time = time.next_up();
    }
}

#[test]
fn the_value_never_steps_back_between_cruise_and_deceleration() {
    let scaling = Trapezoidal::new(1.423_33_f32, 2.127_161_5).unwrap();
    // Cruise ends one ramp before the end; walk across that instant one representable time at a time.
    let ramp_time = scaling.peak_rate() / scaling.peak_acceleration();
    let mut time = scaling.duration() - ramp_time;
    for _ in 0..16 {
        time = time.next_down();
    }
    let mut last_value = 0.0;
    for _ in 0..32 {
        let sample = scaling.sample(time).unwrap();
        assert!(
            sample.value >= last_value,
            "stepped back at {time}: {} < {last_value}",
            sample.value
        );
        assert!(sample.rate <= scaling.peak_rate());
        last_value = sample.value;
        time = time.next_up();
    }
}
