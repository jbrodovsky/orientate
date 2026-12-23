//! Regression test for <https://github.com/jbrodovsky/orientate/issues/79>.

use core::f64::consts::PI;

use estimate::manifold::so3::{Left, Right, So3};
use nalgebra::{Unit, UnitQuaternion, Vector3};
use orientate::Configuration;

/// A start attitude and one a half turn away from it.
fn half_turn(index: u32) -> (UnitQuaternion<f64>, UnitQuaternion<f64>) {
    let index = f64::from(index);
    let (roll, pitch, yaw) = (index * 0.137, index * 0.293, index * 0.419);
    let start = UnitQuaternion::from_euler_angles(roll, pitch, yaw);
    let axis = Unit::new_normalize(Vector3::new((roll + 1.0).cos(), (pitch + 2.0).sin(), (yaw + 3.0).cos()));
    (start, start * UnitQuaternion::from_axis_angle(&axis, PI))
}

#[test]
fn interpolation_keeps_the_quaternion_sign_across_one_half() {
    for index in 0..5_000 {
        let (start, goal) = half_turn(index);
        let right = So3::<f64, Right>::from_unit_quaternion(start);
        let right_goal = So3::<f64, Right>::from_unit_quaternion(goal);
        let before = right.interpolate(&right_goal, 0.5);
        let after = right.interpolate(&right_goal, 0.5_f64.next_up());
        let dot = before.unit_quaternion().coords.dot(&after.unit_quaternion().coords);
        assert!(dot > 0.0, "right, pair {index}: {dot}");

        let left = So3::<f64, Left>::from_unit_quaternion(start);
        let left_goal = So3::<f64, Left>::from_unit_quaternion(goal);
        let before = left.interpolate(&left_goal, 0.5);
        let after = left.interpolate(&left_goal, 0.5_f64.next_up());
        let dot = before.unit_quaternion().coords.dot(&after.unit_quaternion().coords);
        assert!(dot > 0.0, "left, pair {index}: {dot}");
    }
}
