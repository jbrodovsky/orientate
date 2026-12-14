//! Serde round trips and rejections for the wire-format types (docs/design.md, decision 20).
//!
//! JSON stands in for any format: what matters is that a value read back is the value written,
//! and that a validated type read off a link is checked exactly as its constructor checks it.
#![cfg(feature = "serde")]

use nalgebra::{SVector, Unit, UnitQuaternion, Vector2, Vector3};
use orientate::{Mission, OrientationSetpoint, Setpoint, SwitchingRule, Trajectory, TrajectoryPoint, Waypoint};
use proptest::prelude::*;

/// Finite 3-vectors over a wide range.
fn finite_vector() -> impl Strategy<Value = Vector3<f64>> {
    proptest::array::uniform3(-1.0e6..1.0e6_f64).prop_map(Vector3::from)
}

#[test]
fn setpoint_round_trips_with_named_fields() {
    let setpoint = Setpoint::new(
        Vector2::new(1.0, -2.0),
        Vector2::new(0.5, 0.0),
        Vector2::new(0.0, -9.81),
    );
    let json = serde_json::to_string(&setpoint).unwrap();
    assert_eq!(
        json,
        r#"{"position":[1.0,-2.0],"velocity":[0.5,0.0],"acceleration":[0.0,-9.81]}"#
    );
    assert_eq!(serde_json::from_str::<Setpoint<f64, 2>>(&json).unwrap(), setpoint);
}

#[test]
fn waypoint_round_trips_and_optional_fields_default() {
    let waypoint = Waypoint::builder(Vector3::new(100.0, 50.0, -20.0), 2.0)
        .speed(5.0)
        .hold_time(30.0)
        .build()
        .unwrap();
    let json = serde_json::to_string(&waypoint).unwrap();
    assert_eq!(serde_json::from_str::<Waypoint<f64, 3>>(&json).unwrap(), waypoint);

    let minimal: Waypoint<f64, 3> =
        serde_json::from_str(r#"{"configuration":[1.0,2.0,3.0],"acceptance_radius":0.5}"#).unwrap();
    assert_eq!(minimal, Waypoint::new(Vector3::new(1.0, 2.0, 3.0), 0.5).unwrap());
    assert_eq!(minimal.speed(), None);
    assert_eq!(minimal.hold_time(), 0.0);
}

#[test]
fn waypoint_read_off_a_link_is_checked() {
    let cases = [
        r#"{"configuration":[0.0,0.0],"acceptance_radius":-1.0}"#,
        r#"{"configuration":[0.0,0.0],"acceptance_radius":1.0,"speed":0.0}"#,
        r#"{"configuration":[0.0,0.0],"acceptance_radius":1.0,"hold_time":-2.0}"#,
    ];
    for json in cases {
        let error = serde_json::from_str::<Waypoint<f64, 2>>(json).unwrap_err();
        assert!(
            error.to_string().contains("parameter is outside its valid range"),
            "{error}"
        );
    }
    // A misspelled optional field is refused, not ignored: otherwise the hold would be zero.
    let misspelled = r#"{"configuration":[0.0,0.0],"acceptance_radius":1.0,"hold_tme":30.0}"#;
    let error = serde_json::from_str::<Waypoint<f64, 2>>(misspelled).unwrap_err();
    assert!(error.to_string().contains("unknown field `hold_tme`"), "{error}");
    // A configuration of the wrong dimension is a format error, never a panic.
    assert!(serde_json::from_str::<Waypoint<f64, 2>>(r#"{"configuration":[0.0],"acceptance_radius":1.0}"#).is_err());
}

#[test]
fn trajectory_is_a_sequence_and_round_trips() {
    let points = [
        TrajectoryPoint::new(0.0, Setpoint::hold(Vector2::new(0.0, 0.0))),
        TrajectoryPoint::new(1.5, Setpoint::hold(Vector2::new(1.0, 1.0))),
    ];
    let trajectory = Trajectory::<f64, 2, 4>::from_points(&points).unwrap();
    let json = serde_json::to_string(&trajectory).unwrap();
    assert!(json.starts_with(r#"[{"time":0.0,"setpoint":"#), "{json}");
    assert_eq!(
        serde_json::from_str::<Trajectory<f64, 2, 4>>(&json).unwrap(),
        trajectory
    );
    assert_eq!(serde_json::to_string(&Trajectory::<f64, 2, 4>::new()).unwrap(), "[]");
}

#[test]
fn trajectory_read_off_a_link_is_checked() {
    let point = |time: f64| TrajectoryPoint::new(time, Setpoint::hold(Vector2::new(time, 0.0)));
    let out_of_order = serde_json::to_string(&[point(1.0), point(0.5)]).unwrap();
    let error = serde_json::from_str::<Trajectory<f64, 2, 4>>(&out_of_order).unwrap_err();
    assert!(
        error.to_string().contains("parameter is outside its valid range"),
        "{error}"
    );

    // The error names the bad point, so a long upload can be fixed.
    let duplicate = serde_json::to_string(&[point(0.0), point(1.0), point(1.0)]).unwrap();
    let error = serde_json::from_str::<Trajectory<f64, 2, 4>>(&duplicate).unwrap_err();
    assert!(error.to_string().starts_with("point 2: "), "{error}");

    // Plain-data types refuse unknown fields too.
    let extra = r#"[{"time":0.0,"setpoint":{"position":[0.0,0.0],"velocity":[0.0,0.0],"acceleration":[0.0,0.0],"jerk":[0.0,0.0]}}]"#;
    let error = serde_json::from_str::<Trajectory<f64, 2, 4>>(extra).unwrap_err();
    assert!(error.to_string().contains("unknown field `jerk`"), "{error}");
    let extra =
        r#"[{"time":0.0,"tme":1.0,"setpoint":{"position":[0.0,0.0],"velocity":[0.0,0.0],"acceleration":[0.0,0.0]}}]"#;
    let error = serde_json::from_str::<Trajectory<f64, 2, 4>>(extra).unwrap_err();
    assert!(error.to_string().contains("unknown field `tme`"), "{error}");

    let too_many = serde_json::to_string(&[point(0.0), point(1.0), point(2.0)]).unwrap();
    let error = serde_json::from_str::<Trajectory<f64, 2, 2>>(&too_many).unwrap_err();
    assert!(error.to_string().contains("capacity of 2 exceeded"), "{error}");

    assert!(serde_json::from_str::<Trajectory<f64, 2, 2>>(r#"{"time":0.0}"#).is_err());
}

#[test]
fn orientation_setpoint_round_trips_as_xyzw() {
    let setpoint = OrientationSetpoint::new(
        UnitQuaternion::identity(),
        Vector3::new(0.0, 0.0, 0.1),
        Vector3::new(0.0, -0.5, 0.0),
    );
    let json = serde_json::to_string(&setpoint).unwrap();
    assert_eq!(
        json,
        r#"{"orientation":[0.0,0.0,0.0,1.0],"angular_velocity":[0.0,0.0,0.1],"angular_acceleration":[0.0,-0.5,0.0]}"#
    );
    assert_eq!(
        serde_json::from_str::<OrientationSetpoint<f64>>(&json).unwrap(),
        setpoint
    );
}

#[test]
fn orientation_read_off_a_link_is_normalized_or_refused() {
    let read = |orientation: &str| {
        serde_json::from_str::<OrientationSetpoint<f64>>(&format!(
            r#"{{"orientation":{orientation},"angular_velocity":[0.0,0.0,0.0],"angular_acceleration":[0.0,0.0,0.0]}}"#
        ))
    };
    // A quaternion of norm 2 is read as the rotation it points along, not as a scaling.
    let setpoint = read("[0.0,0.0,0.0,2.0]").unwrap();
    assert_eq!(setpoint.orientation, UnitQuaternion::identity());
    assert_eq!(setpoint.orientation.norm(), 1.0);

    let error = read("[0.0,0.0,0.0,0.0]").unwrap_err();
    assert!(
        error.to_string().contains("parameter is outside its valid range"),
        "{error}"
    );
    // Coordinates whose squares would overflow or underflow still normalize exactly: a half
    // turn about (1, 1, 0), and the identity.
    let half_turn = read("[1e200,1e200,0.0,0.0]").unwrap().orientation;
    assert!((half_turn.norm() - 1.0).abs() <= f64::EPSILON, "{half_turn}");
    assert!(
        half_turn.angle_to(&UnitQuaternion::from_scaled_axis(
            Vector3::new(1.0, 1.0, 0.0).normalize() * core::f64::consts::PI
        )) < 1e-15
    );
    for tiny in ["[0.0,0.0,0.0,3e-161]", "[0.0,0.0,0.0,1e-200]", "[0.0,0.0,0.0,5e-324]"] {
        assert_eq!(read(tiny).unwrap().orientation, UnitQuaternion::identity(), "{tiny}");
    }
    assert!(read("[0.0,0.0,1.0]").is_err());

    let extra = r#"{"orientation":[0.0,0.0,0.0,1.0],"angular_velocity":[0.0,0.0,0.0],"angular_acceleration":[0.0,0.0,0.0],"angular_jerk":[0.0,0.0,0.0]}"#;
    let error = serde_json::from_str::<OrientationSetpoint<f64>>(extra).unwrap_err();
    assert!(error.to_string().contains("unknown field `angular_jerk`"), "{error}");
}

#[test]
fn mission_is_a_sequence_of_waypoints_and_round_trips() {
    let mission = Mission::<f64, 2, 4>::from_waypoints(&[
        Waypoint::builder(Vector2::new(10.0, 0.0), 0.5)
            .hold_time(2.0)
            .build()
            .unwrap(),
        Waypoint::new(Vector2::new(10.0, 10.0), 0.5).unwrap(),
    ])
    .unwrap();
    let json = serde_json::to_string(&mission).unwrap();
    assert!(json.starts_with(r#"[{"configuration":[10.0,0.0],"#), "{json}");
    assert_eq!(serde_json::from_str::<Mission<f64, 2, 4>>(&json).unwrap(), mission);
    assert_eq!(serde_json::to_string(&Mission::<f64, 2, 4>::new()).unwrap(), "[]");

    assert_eq!(
        serde_json::to_string(&SwitchingRule::AcceptanceRadiusOrLegPlane).unwrap(),
        r#""AcceptanceRadiusOrLegPlane""#
    );
    assert_eq!(
        serde_json::from_str::<SwitchingRule>(r#""AcceptanceRadius""#).unwrap(),
        SwitchingRule::AcceptanceRadius
    );
    assert!(serde_json::from_str::<SwitchingRule>(r#""Nearest""#).is_err());
}

#[test]
fn mission_read_off_a_link_is_checked() {
    // Every waypoint is checked through its builder.
    let bad_radius =
        r#"[{"configuration":[0.0,0.0],"acceptance_radius":1.0},{"configuration":[1.0,0.0],"acceptance_radius":0.0}]"#;
    let error = serde_json::from_str::<Mission<f64, 2, 4>>(bad_radius).unwrap_err();
    assert!(
        error.to_string().contains("parameter is outside its valid range"),
        "{error}"
    );
    let misspelled = r#"[{"configuration":[0.0,0.0],"acceptance_radius":1.0,"hold_tme":5.0}]"#;
    let error = serde_json::from_str::<Mission<f64, 2, 4>>(misspelled).unwrap_err();
    assert!(error.to_string().contains("unknown field `hold_tme`"), "{error}");

    // The capacity is checked, and the error names the waypoint that didn't fit.
    let waypoint = Waypoint::new(Vector2::new(1.0, 2.0), 0.1).unwrap();
    let too_many = serde_json::to_string(&[waypoint; 3]).unwrap();
    let error = serde_json::from_str::<Mission<f64, 2, 2>>(&too_many).unwrap_err();
    assert!(
        error.to_string().starts_with("waypoint 2: capacity of 2 exceeded"),
        "{error}"
    );

    assert!(serde_json::from_str::<Mission<f64, 2, 2>>(r#"{"configuration":[0.0,0.0]}"#).is_err());
}

#[test]
fn works_in_f32() {
    let waypoint = Waypoint::new(SVector::<f32, 6>::repeat(0.25), 0.01).unwrap();
    let json = serde_json::to_string(&waypoint).unwrap();
    assert_eq!(serde_json::from_str::<Waypoint<f32, 6>>(&json).unwrap(), waypoint);
}

proptest! {
    /// Any trajectory reads back bit for bit: JSON writes the shortest decimal that parses back
    /// to the same float, given serde_json's `float_roundtrip` feature.
    #[test]
    fn any_trajectory_round_trips(
        samples in proptest::collection::vec((0.0..1.0e3_f64, finite_vector(), finite_vector()), 0..8),
    ) {
        let mut trajectory = Trajectory::<f64, 3, 8>::new();
        let mut time = 0.0;
        for (gap, position, velocity) in samples {
            time += gap + 1e-3;
            trajectory.push(TrajectoryPoint::new(time, Setpoint::new(position, velocity, SVector::zeros()))).unwrap();
        }
        let json = serde_json::to_string(&trajectory).unwrap();
        prop_assert_eq!(serde_json::from_str::<Trajectory<f64, 3, 8>>(&json).unwrap(), trajectory);
    }

    /// Any orientation setpoint reads back with its vectors bit for bit, and its orientation
    /// within an ulp: renormalizing a quaternion whose norm rounds to $1 \pm \epsilon$ may move
    /// its last bit.
    #[test]
    fn any_orientation_setpoint_round_trips(
        axis in finite_vector().prop_filter("a rotation axis", |axis| axis.norm() > 1e-3),
        angle in -core::f64::consts::PI..core::f64::consts::PI,
        angular_velocity in finite_vector(),
        angular_acceleration in finite_vector(),
    ) {
        let orientation = UnitQuaternion::from_axis_angle(&Unit::new_normalize(axis), angle);
        let setpoint = OrientationSetpoint::new(orientation, angular_velocity, angular_acceleration);
        let json = serde_json::to_string(&setpoint).unwrap();
        let read = serde_json::from_str::<OrientationSetpoint<f64>>(&json).unwrap();
        prop_assert_eq!(read.angular_velocity, setpoint.angular_velocity);
        prop_assert_eq!(read.angular_acceleration, setpoint.angular_acceleration);
        prop_assert!((read.orientation.coords - setpoint.orientation.coords).amax() <= f64::EPSILON);
    }

    /// Any mission reads back bit for bit, optional fields included.
    #[test]
    fn any_mission_round_trips(
        waypoints in proptest::collection::vec(
            (finite_vector(), 1.0e-6..1.0e3_f64, proptest::option::of(1.0e-6..1.0e3_f64), 0.0..1.0e3_f64),
            0..8,
        ),
    ) {
        let mut mission = Mission::<f64, 3, 8>::new();
        for (configuration, radius, speed, hold_time) in waypoints {
            let mut builder = Waypoint::builder(configuration, radius).hold_time(hold_time);
            if let Some(speed) = speed {
                builder = builder.speed(speed);
            }
            mission.push(builder.build().unwrap()).unwrap();
        }
        let json = serde_json::to_string(&mission).unwrap();
        prop_assert_eq!(serde_json::from_str::<Mission<f64, 3, 8>>(&json).unwrap(), mission);
    }
}
