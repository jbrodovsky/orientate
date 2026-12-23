//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/80>.

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::pronav::{
    AugmentationBase, AugmentedProportionalNavigation, Engagement, PureProportionalNavigation, TerminalAngleGuidance,
};

type Vector = Vector2<f64>;

const fn engagement(pursuer: [Vector; 2], target: [Vector; 2], acceleration: Vector) -> Engagement<f64, 2> {
    Engagement::new(
        VehicleState::new(pursuer[0], pursuer[1]),
        VehicleState::new(target[0], target[1]),
        acceleration,
    )
}

fn assert_full_left(command: Vector) {
    assert!((command - Vector::new(0.0, 100.0)).norm() < 1e-9, "{command}");
}

#[test]
fn an_overflowing_pn_term_is_not_cancelled_by_the_augmentation() {
    let pursuer = [Vector::zeros(), Vector::new(300.0, 0.0)];
    let target = [Vector::new(1e-305, 0.0), Vector::new(0.0, 100.0)];
    for base in [AugmentationBase::True, AugmentationBase::Pure] {
        let mut law = AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 100.0, base).unwrap();
        for acceleration in [-50.0, -100.0] {
            let state = engagement(pursuer, target, Vector::new(0.0, acceleration));
            assert_full_left(law.update(&state, 0.01).unwrap().acceleration);
        }
    }
}

#[test]
fn terminal_angle_guidance_keeps_the_sign_of_an_overflowing_pn_term() {
    let state = engagement(
        [Vector::zeros(), Vector::new(1e-100, -1e200)],
        [Vector::new(1e-200, 0.0), Vector::zeros()],
        Vector::new(0.0, -100.0),
    );
    let mut law = TerminalAngleGuidance::<f64, 2>::new(Vector::new(1.0, 0.0), 100.0).unwrap();
    assert_full_left(law.update(&state, 0.01).unwrap().acceleration);
}

#[test]
fn huge_inputs_saturate_instead_of_failing() {
    let state = engagement(
        [Vector::zeros(), Vector::new(300.0, 0.0)],
        [Vector::new(1000.0, 0.0), Vector::zeros()],
        Vector::new(0.0, 1e308),
    );
    let mut augmented = AugmentedProportionalNavigation::<f64, 2>::new(4.0, 100.0).unwrap();
    assert_full_left(augmented.update(&state, 0.01).unwrap().acceleration);

    let state = engagement(
        [Vector::zeros(), Vector::new(1e200, 0.0)],
        [Vector::new(1.0, 0.0), Vector::new(0.0, 1e200)],
        Vector::zeros(),
    );
    let mut pure = PureProportionalNavigation::<f64, 2>::new(3.0, 100.0).unwrap();
    assert!(pure.update(&state, 0.01).is_ok());
}

#[test]
fn a_head_on_course_keeps_the_target_acceleration_when_the_gains_overflow() {
    let state = engagement(
        [Vector::zeros(), Vector::new(1e308, 0.0)],
        [Vector::new(1000.0, 0.0), Vector::zeros()],
        Vector::new(0.0, 50.0),
    );
    for base in [AugmentationBase::True, AugmentationBase::Pure] {
        let mut law = AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 100.0, base).unwrap();
        assert_full_left(law.update(&state, 0.01).unwrap().acceleration);
    }
    let state = engagement(
        [Vector::zeros(), Vector::new(1e308, 0.0)],
        [Vector::new(1.0, 0.0), Vector::zeros()],
        Vector::new(0.0, 50.0),
    );
    let mut law = TerminalAngleGuidance::<f64, 2>::new(Vector::new(1.0, 0.0), 100.0).unwrap();
    assert_full_left(law.update(&state, 0.01).unwrap().acceleration);
}
