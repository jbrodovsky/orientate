//! Regression tests for <https://github.com/jbrodovsky/orientate/issues/97>.

use core::f64::consts::FRAC_1_SQRT_2;
use nalgebra::{Vector2, Vector3};
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::pronav::{
    AugmentationBase, AugmentedProportionalNavigation, Engagement, PureProportionalNavigation, TerminalAngleGuidance,
};

#[test]
fn augmented_pn_handles_huge_target_acceleration_with_diagonal_axis() {
    let unit_diag_f64 = Vector2::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let pursuer_f64 = VehicleState::new(Vector2::zeros(), Vector2::new(100.0, 100.0));
    let target_f64 = VehicleState::new(Vector2::new(1000.0, 1000.0), Vector2::zeros());

    for accel in [
        Vector2::new(1.5e308_f64, 0.0),
        Vector2::new(1.5e308_f64, 1.2e308),
        Vector2::new(1.5e308_f64, -1.5e308),
    ] {
        let state = Engagement::new(pursuer_f64, target_f64, accel);
        for base in [AugmentationBase::True, AugmentationBase::Pure] {
            let mut law = AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 100.0, base).unwrap();
            let command = law.update(&state, 0.01).unwrap().acceleration;
            assert!((command.norm() - 100.0).abs() < 1e-9, "{base:?}: {command:?}");
            assert!(
                command.dot(&unit_diag_f64).abs() < 1e-9,
                "{base:?} not orthogonal: {command:?}"
            );
        }
    }
    let parallel_state_f64 = Engagement::new(pursuer_f64, target_f64, Vector2::new(1.5e308_f64, 1.5e308));
    for base in [AugmentationBase::True, AugmentationBase::Pure] {
        let mut law = AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 100.0, base).unwrap();
        let command = law.update(&parallel_state_f64, 0.01).unwrap().acceleration;
        assert!(command.iter().all(|value| value.is_finite()), "{base:?}: {command:?}");
        assert!(command.norm() <= 100.0 + 1e-9, "{base:?}: {command:?}");
    }

    let diag_f32 = core::f32::consts::FRAC_1_SQRT_2;
    let unit_diag_f32 = Vector2::new(diag_f32, diag_f32);
    let pursuer_f32 = VehicleState::new(Vector2::zeros(), Vector2::new(100.0_f32, 100.0));
    let target_f32 = VehicleState::new(Vector2::new(1000.0_f32, 1000.0), Vector2::zeros());
    for accel in [
        Vector2::new(2.5e38_f32, 0.0),
        Vector2::new(2.5e38_f32, 2.4e38),
        Vector2::new(2.5e38_f32, -2.5e38),
    ] {
        let state_f32 = Engagement::new(pursuer_f32, target_f32, accel);
        for base in [AugmentationBase::True, AugmentationBase::Pure] {
            let mut law = AugmentedProportionalNavigation::<f32, 2>::with_base(4.0, 100.0, base).unwrap();
            let command = law.update(&state_f32, 0.01).unwrap().acceleration;
            assert!((command.norm() - 100.0).abs() < 1e-3, "{base:?}: {command:?}");
            assert!(
                command.dot(&unit_diag_f32).abs() < 1e-3,
                "{base:?} not orthogonal: {command:?}"
            );
        }
    }
    let parallel_state_f32 = Engagement::new(pursuer_f32, target_f32, Vector2::new(2.5e38_f32, 2.5e38));
    for base in [AugmentationBase::True, AugmentationBase::Pure] {
        let mut law = AugmentedProportionalNavigation::<f32, 2>::with_base(4.0, 100.0, base).unwrap();
        let command = law.update(&parallel_state_f32, 0.01).unwrap().acceleration;
        assert!(command.iter().all(|value| value.is_finite()), "{base:?}: {command:?}");
        assert!(command.norm() <= 100.0 + 1e-3, "{base:?}: {command:?}");
    }
}

#[test]
fn terminal_angle_handles_huge_target_acceleration_with_diagonal_los() {
    let unit_diag_f64 = Vector2::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let pursuer_f64 = VehicleState::new(Vector2::zeros(), Vector2::new(100.0_f64, 100.0));
    let target_f64 = VehicleState::new(Vector2::new(1000.0_f64, 1000.0), Vector2::zeros());
    let state_f64 = Engagement::new(pursuer_f64, target_f64, Vector2::new(1.5e308, 1.2e308));
    let mut law_f64 = TerminalAngleGuidance::<f64, 2>::new(Vector2::new(1.0, 0.0), 100.0).unwrap();
    let command_f64 = law_f64.update(&state_f64, 0.01).unwrap().acceleration;
    assert!((command_f64.norm() - 100.0).abs() < 1e-9, "{command_f64:?}");
    assert!(
        command_f64.dot(&unit_diag_f64).abs() < 1e-9,
        "f64 not orthogonal: {command_f64:?}"
    );

    let diag_f32 = core::f32::consts::FRAC_1_SQRT_2;
    let unit_diag_f32 = Vector2::new(diag_f32, diag_f32);
    let pursuer_f32 = VehicleState::new(Vector2::zeros(), Vector2::new(100.0_f32, 100.0));
    let target_f32 = VehicleState::new(Vector2::new(1000.0_f32, 1000.0), Vector2::zeros());
    let state_f32 = Engagement::new(pursuer_f32, target_f32, Vector2::new(2.5e38_f32, 2.4e38));
    let mut law_f32 = TerminalAngleGuidance::<f32, 2>::new(Vector2::new(1.0, 0.0), 100.0).unwrap();
    let command_f32 = law_f32.update(&state_f32, 0.01).unwrap().acceleration;
    assert!((command_f32.norm() - 100.0).abs() < 1e-3, "{command_f32:?}");
    assert!(
        command_f32.dot(&unit_diag_f32).abs() < 1e-3,
        "f32 not orthogonal: {command_f32:?}"
    );
}

#[test]
fn terminal_angle_handles_bias_velocity_overflow() {
    let state_f64 = Engagement::new(
        VehicleState::new(Vector2::zeros(), Vector2::new(1e308_f64, 0.0)),
        VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::new(0.0, 1e308)),
        Vector2::zeros(),
    );
    let mut law_f64 = TerminalAngleGuidance::<f64, 2>::new(Vector2::new(0.0, -1.0), 100.0).unwrap();
    let command_f64 = law_f64.update(&state_f64, 0.01).unwrap().acceleration;
    assert!(
        (command_f64 - Vector2::new(0.0, 100.0)).norm() < 1e-9,
        "{command_f64:?}"
    );

    let state_f32 = Engagement::new(
        VehicleState::new(Vector2::zeros(), Vector2::new(2e38_f32, 0.0)),
        VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::new(0.0, 2e38)),
        Vector2::zeros(),
    );
    let mut law_f32 = TerminalAngleGuidance::<f32, 2>::new(Vector2::new(0.0, -1.0), 100.0).unwrap();
    let command_f32 = law_f32.update(&state_f32, 0.01).unwrap().acceleration;
    assert!(
        (command_f32 - Vector2::new(0.0, 100.0)).norm() < 1e-3,
        "{command_f32:?}"
    );
}

#[test]
fn terminal_angle_handles_pursuer_speed_overflow() {
    let state_f64 = Engagement::new(
        VehicleState::new(Vector2::zeros(), Vector2::new(1.5e308_f64, 1.5e308)),
        VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::zeros()),
        Vector2::zeros(),
    );
    let mut law_f64 = TerminalAngleGuidance::<f64, 2>::new(Vector2::new(0.0, -1.0), 100.0).unwrap();
    let command_f64 = law_f64.update(&state_f64, 0.01).unwrap().acceleration;
    assert!((command_f64.norm() - 100.0).abs() < 1e-9, "{command_f64:?}");

    let state_f32 = Engagement::new(
        VehicleState::new(Vector2::zeros(), Vector2::new(2.5e38_f32, 2.5e38)),
        VehicleState::new(Vector2::new(1000.0, 0.0), Vector2::zeros()),
        Vector2::zeros(),
    );
    let mut law_f32 = TerminalAngleGuidance::<f32, 2>::new(Vector2::new(0.0, -1.0), 100.0).unwrap();
    let command_f32 = law_f32.update(&state_f32, 0.01).unwrap().acceleration;
    assert!((command_f32.norm() - 100.0).abs() < 1e-3, "{command_f32:?}");
}

#[test]
fn apn_pure_handles_pursuer_speed_overflow_in_2d_and_3d() {
    let pursuer_2d_f64 = VehicleState::new(Vector2::zeros(), Vector2::new(1.5e308_f64, 1.5e308));
    let target_2d_f64 = VehicleState::new(Vector2::new(1000.0_f64, 0.0), Vector2::zeros());
    let mut apn_2d_f64 =
        AugmentedProportionalNavigation::<f64, 2>::with_base(4.0, 100.0, AugmentationBase::Pure).unwrap();
    let mut ppn_2d_f64 = PureProportionalNavigation::<f64, 2>::new(4.0, 100.0).unwrap();
    let zero_2d_f64 = Engagement::new(pursuer_2d_f64, target_2d_f64, Vector2::zeros());
    let apn_cmd = apn_2d_f64.update(&zero_2d_f64, 0.01).unwrap().acceleration;
    let ppn_cmd = ppn_2d_f64.update(&zero_2d_f64, 0.01).unwrap().acceleration;
    assert!((apn_cmd - ppn_cmd).norm() < 1e-9, "{apn_cmd:?} != {ppn_cmd:?}");
    let accel_2d_f64 = Engagement::new(pursuer_2d_f64, target_2d_f64, Vector2::new(0.0, 10.0));
    let cmd = apn_2d_f64.update(&accel_2d_f64, 0.01).unwrap().acceleration;
    assert!(
        cmd.iter().all(|v| v.is_finite()) && cmd.norm() <= 100.0 + 1e-9,
        "{cmd:?}"
    );

    let pursuer_2d_f32 = VehicleState::new(Vector2::zeros(), Vector2::new(2.5e38_f32, 2.5e38));
    let target_2d_f32 = VehicleState::new(Vector2::new(1000.0_f32, 0.0), Vector2::zeros());
    let mut apn_2d_f32 =
        AugmentedProportionalNavigation::<f32, 2>::with_base(4.0, 100.0, AugmentationBase::Pure).unwrap();
    let mut ppn_2d_f32 = PureProportionalNavigation::<f32, 2>::new(4.0, 100.0).unwrap();
    let zero_2d_f32 = Engagement::new(pursuer_2d_f32, target_2d_f32, Vector2::zeros());
    let apn_cmd = apn_2d_f32.update(&zero_2d_f32, 0.01).unwrap().acceleration;
    let ppn_cmd = ppn_2d_f32.update(&zero_2d_f32, 0.01).unwrap().acceleration;
    assert!((apn_cmd - ppn_cmd).norm() < 1e-3, "{apn_cmd:?} != {ppn_cmd:?}");
    let accel_2d_f32 = Engagement::new(pursuer_2d_f32, target_2d_f32, Vector2::new(0.0, 10.0));
    let cmd = apn_2d_f32.update(&accel_2d_f32, 0.01).unwrap().acceleration;
    assert!(
        cmd.iter().all(|v| v.is_finite()) && cmd.norm() <= 100.0 + 1e-3,
        "{cmd:?}"
    );

    let pursuer_3d_f64 = VehicleState::new(Vector3::zeros(), Vector3::new(1.2e308_f64, 1.2e308, 1.2e308));
    let target_3d_f64 = VehicleState::new(Vector3::new(1000.0_f64, 0.0, 0.0), Vector3::zeros());
    let mut apn_3d_f64 =
        AugmentedProportionalNavigation::<f64, 3>::with_base(4.0, 100.0, AugmentationBase::Pure).unwrap();
    let mut ppn_3d_f64 = PureProportionalNavigation::<f64, 3>::new(4.0, 100.0).unwrap();
    let zero_3d_f64 = Engagement::new(pursuer_3d_f64, target_3d_f64, Vector3::zeros());
    let apn_cmd = apn_3d_f64.update(&zero_3d_f64, 0.01).unwrap().acceleration;
    let ppn_cmd = ppn_3d_f64.update(&zero_3d_f64, 0.01).unwrap().acceleration;
    assert!((apn_cmd - ppn_cmd).norm() < 1e-9, "{apn_cmd:?} != {ppn_cmd:?}");
    let accel_3d_f64 = Engagement::new(pursuer_3d_f64, target_3d_f64, Vector3::new(0.0, 10.0, 0.0));
    let cmd = apn_3d_f64.update(&accel_3d_f64, 0.01).unwrap().acceleration;
    assert!(
        cmd.iter().all(|v| v.is_finite()) && cmd.norm() <= 100.0 + 1e-9,
        "{cmd:?}"
    );

    let pursuer_3d_f32 = VehicleState::new(Vector3::zeros(), Vector3::new(2.0e38_f32, 2.0e38, 2.0e38));
    let target_3d_f32 = VehicleState::new(Vector3::new(1000.0_f32, 0.0, 0.0), Vector3::zeros());
    let mut apn_3d_f32 =
        AugmentedProportionalNavigation::<f32, 3>::with_base(4.0, 100.0, AugmentationBase::Pure).unwrap();
    let mut ppn_3d_f32 = PureProportionalNavigation::<f32, 3>::new(4.0, 100.0).unwrap();
    let zero_3d_f32 = Engagement::new(pursuer_3d_f32, target_3d_f32, Vector3::zeros());
    let apn_cmd = apn_3d_f32.update(&zero_3d_f32, 0.01).unwrap().acceleration;
    let ppn_cmd = ppn_3d_f32.update(&zero_3d_f32, 0.01).unwrap().acceleration;
    assert!((apn_cmd - ppn_cmd).norm() < 1e-3, "{apn_cmd:?} != {ppn_cmd:?}");
    let accel_3d_f32 = Engagement::new(pursuer_3d_f32, target_3d_f32, Vector3::new(0.0, 10.0, 0.0));
    let cmd = apn_3d_f32.update(&accel_3d_f32, 0.01).unwrap().acceleration;
    assert!(
        cmd.iter().all(|v| v.is_finite()) && cmd.norm() <= 100.0 + 1e-3,
        "{cmd:?}"
    );
}

#[test]
fn parallel_3d_target_acceleration_does_not_leak_along_los() {
    let unit_los_f64 = Vector3::new(1.0_f64, 1.0, 1.0).normalize();
    let state_f64 = Engagement::new(
        VehicleState::new(Vector3::zeros(), Vector3::new(100.0, 100.0, 100.0)),
        VehicleState::new(Vector3::new(1000.0, 1000.0, 1000.0), Vector3::zeros()),
        Vector3::new(1.2e308, 1.2e308, 1.2e308),
    );
    let mut apn_f64 = AugmentedProportionalNavigation::<f64, 3>::with_base(4.0, 100.0, AugmentationBase::True).unwrap();
    let apn_cmd_f64 = apn_f64.update(&state_f64, 0.01).unwrap().acceleration;
    assert!(apn_cmd_f64.iter().all(|v| v.is_finite()), "{apn_cmd_f64:?}");
    assert!(apn_cmd_f64.norm() <= 100.0 + 1e-9, "{apn_cmd_f64:?}");
    assert!(
        apn_cmd_f64.dot(&unit_los_f64).abs() < 1e-9,
        "APN f64 leak: {apn_cmd_f64:?}"
    );

    let mut tag_f64 = TerminalAngleGuidance::<f64, 3>::new(Vector3::new(1.0, 1.0, 1.0), 100.0).unwrap();
    let tag_cmd_f64 = tag_f64.update(&state_f64, 0.01).unwrap().acceleration;
    assert!(tag_cmd_f64.iter().all(|v| v.is_finite()), "{tag_cmd_f64:?}");
    assert!(tag_cmd_f64.norm() <= 100.0 + 1e-9, "{tag_cmd_f64:?}");
    assert!(
        tag_cmd_f64.dot(&unit_los_f64).abs() < 1e-9,
        "TAG f64 leak: {tag_cmd_f64:?}"
    );

    let unit_los_f32 = Vector3::new(1.0_f32, 1.0, 1.0).normalize();
    let state_f32 = Engagement::new(
        VehicleState::new(Vector3::zeros(), Vector3::new(100.0_f32, 100.0, 100.0)),
        VehicleState::new(Vector3::new(1000.0_f32, 1000.0, 1000.0), Vector3::zeros()),
        Vector3::new(2.0e38_f32, 2.0e38, 2.0e38),
    );
    let mut apn_f32 = AugmentedProportionalNavigation::<f32, 3>::with_base(4.0, 100.0, AugmentationBase::True).unwrap();
    let apn_cmd_f32 = apn_f32.update(&state_f32, 0.01).unwrap().acceleration;
    assert!(apn_cmd_f32.iter().all(|v| v.is_finite()), "{apn_cmd_f32:?}");
    assert!(apn_cmd_f32.norm() <= 100.0 + 1e-3, "{apn_cmd_f32:?}");
    assert!(
        apn_cmd_f32.dot(&unit_los_f32).abs() < 1e-3,
        "APN f32 leak: {apn_cmd_f32:?}"
    );

    let mut tag_f32 = TerminalAngleGuidance::<f32, 3>::new(Vector3::new(1.0, 1.0, 1.0), 100.0).unwrap();
    let tag_cmd_f32 = tag_f32.update(&state_f32, 0.01).unwrap().acceleration;
    assert!(tag_cmd_f32.iter().all(|v| v.is_finite()), "{tag_cmd_f32:?}");
    assert!(tag_cmd_f32.norm() <= 100.0 + 1e-3, "{tag_cmd_f32:?}");
    assert!(
        tag_cmd_f32.dot(&unit_los_f32).abs() < 1e-3,
        "TAG f32 leak: {tag_cmd_f32:?}"
    );
}
