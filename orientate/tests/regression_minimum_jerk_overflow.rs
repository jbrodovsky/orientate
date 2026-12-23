//! Regression test for <https://github.com/jbrodovsky/orientate/issues/81>.

use orientate::time_scaling::{MinimumJerk, TimeScaling};

#[test]
fn the_shortest_accepted_durations_sample_finite_accelerations() {
    let scaling = MinimumJerk::new(1.302_566_7e-19_f32).unwrap();
    for time in [2.752_615_4e-20_f32, 1.302_566_7e-19 - 2.752_615_4e-20] {
        let sample = scaling.sample(time).unwrap();
        assert!(sample.acceleration.is_finite(), "{sample:?}");
        assert!(sample.acceleration.abs() <= scaling.peak_acceleration());
    }
}
