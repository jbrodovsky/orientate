//! Serde round trips and rejections for the wire-format types (docs/design.md, decision 20).
//!
//! JSON stands in for any format: what matters is that a value read back is the value written,
//! and that a validated type read off a link is checked exactly as its constructor checks it.
#![cfg(feature = "serde")]

use estimate::manifold::Manifold;
use estimate::manifold::so3::{Right, So3};
use nalgebra::{SVector, U3, Unit, UnitQuaternion, Vector2, Vector3};
use orientate::vehicle::VehicleState;
use orientate::vehicle::dubins::{DubinsWord, Pose2};
use orientate::vehicle::formation::{FormationOffset, FormationState, LeaderState};
use orientate::vehicle::pronav::{AccelerationSetpoint, AugmentationBase, Engagement};
use orientate::{Configuration, Mission, Setpoint, SwitchingRule, Trajectory, TrajectoryPoint, Waypoint};
use proptest::prelude::*;

/// A serde-enabled wrapper around `UnitQuaternion<f64>` delegating manifold operations to
/// `So3<f64, Right>`, used to verify that `Setpoint`/`Waypoint` deserialization enforces
/// `Configuration::is_valid` on constrained configurations.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
struct WireOrientation(UnitQuaternion<f64>);

impl Manifold for WireOrientation {
    type Scalar = f64;
    type Dim = U3;

    fn boxplus(&self, delta: &Vector3<f64>) -> Self {
        Self(
            *So3::<f64, Right>::from_unit_quaternion(self.0)
                .boxplus(delta)
                .unit_quaternion(),
        )
    }

    fn boxminus(&self, base: &Self) -> Vector3<f64> {
        So3::<f64, Right>::from_unit_quaternion(self.0).boxminus(&So3::<f64, Right>::from_unit_quaternion(base.0))
    }
}

impl Configuration for WireOrientation {
    fn is_finite(&self) -> bool {
        So3::<f64, Right>::from_unit_quaternion(self.0).is_finite()
    }

    fn origin() -> Self {
        Self(UnitQuaternion::identity())
    }

    fn is_valid(&self) -> bool {
        So3::<f64, Right>::from_unit_quaternion(self.0).is_valid()
    }
}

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
    assert_eq!(
        serde_json::from_str::<Setpoint<SVector<f64, 2>>>(&json).unwrap(),
        setpoint
    );
}

#[test]
fn waypoint_round_trips_and_optional_fields_default() {
    let waypoint = Waypoint::builder(Vector3::new(100.0, 50.0, -20.0), 2.0)
        .speed(5.0)
        .hold_time(30.0)
        .build()
        .unwrap();
    let json = serde_json::to_string(&waypoint).unwrap();
    assert_eq!(
        serde_json::from_str::<Waypoint<SVector<f64, 3>>>(&json).unwrap(),
        waypoint
    );

    let minimal: Waypoint<SVector<f64, 3>> =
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
        let error = serde_json::from_str::<Waypoint<SVector<f64, 2>>>(json).unwrap_err();
        assert!(
            error.to_string().contains("parameter is outside its valid range"),
            "{error}"
        );
    }
    // A misspelled optional field is refused, not ignored: otherwise the hold would be zero.
    let misspelled = r#"{"configuration":[0.0,0.0],"acceptance_radius":1.0,"hold_tme":30.0}"#;
    let error = serde_json::from_str::<Waypoint<SVector<f64, 2>>>(misspelled).unwrap_err();
    assert!(error.to_string().contains("unknown field `hold_tme`"), "{error}");
    // A configuration of the wrong dimension is a format error, never a panic.
    assert!(
        serde_json::from_str::<Waypoint<SVector<f64, 2>>>(r#"{"configuration":[0.0],"acceptance_radius":1.0}"#)
            .is_err()
    );
}

#[test]
fn trajectory_is_a_sequence_and_round_trips() {
    let points = [
        TrajectoryPoint::new(0.0, Setpoint::hold(Vector2::new(0.0, 0.0))),
        TrajectoryPoint::new(1.5, Setpoint::hold(Vector2::new(1.0, 1.0))),
    ];
    let trajectory = Trajectory::<SVector<f64, 2>, 4>::from_points(&points).unwrap();
    let json = serde_json::to_string(&trajectory).unwrap();
    assert!(json.starts_with(r#"[{"time":0.0,"setpoint":"#), "{json}");
    assert_eq!(
        serde_json::from_str::<Trajectory<SVector<f64, 2>, 4>>(&json).unwrap(),
        trajectory
    );
    assert_eq!(
        serde_json::to_string(&Trajectory::<SVector<f64, 2>, 4>::new()).unwrap(),
        "[]"
    );
}

#[test]
fn trajectory_read_off_a_link_is_checked() {
    let point = |time: f64| TrajectoryPoint::new(time, Setpoint::hold(Vector2::new(time, 0.0)));
    let out_of_order = serde_json::to_string(&[point(1.0), point(0.5)]).unwrap();
    let error = serde_json::from_str::<Trajectory<SVector<f64, 2>, 4>>(&out_of_order).unwrap_err();
    assert!(
        error.to_string().contains("parameter is outside its valid range"),
        "{error}"
    );

    // The error names the bad point, so a long upload can be fixed.
    let duplicate = serde_json::to_string(&[point(0.0), point(1.0), point(1.0)]).unwrap();
    let error = serde_json::from_str::<Trajectory<SVector<f64, 2>, 4>>(&duplicate).unwrap_err();
    assert!(error.to_string().starts_with("point 2: "), "{error}");

    // Plain-data types refuse unknown fields too.
    let extra = r#"[{"time":0.0,"setpoint":{"position":[0.0,0.0],"velocity":[0.0,0.0],"acceleration":[0.0,0.0],"jerk":[0.0,0.0]}}]"#;
    let error = serde_json::from_str::<Trajectory<SVector<f64, 2>, 4>>(extra).unwrap_err();
    assert!(error.to_string().contains("unknown field `jerk`"), "{error}");
    let extra =
        r#"[{"time":0.0,"tme":1.0,"setpoint":{"position":[0.0,0.0],"velocity":[0.0,0.0],"acceleration":[0.0,0.0]}}]"#;
    let error = serde_json::from_str::<Trajectory<SVector<f64, 2>, 4>>(extra).unwrap_err();
    assert!(error.to_string().contains("unknown field `tme`"), "{error}");

    let too_many = serde_json::to_string(&[point(0.0), point(1.0), point(2.0)]).unwrap();
    let error = serde_json::from_str::<Trajectory<SVector<f64, 2>, 2>>(&too_many).unwrap_err();
    assert!(error.to_string().contains("capacity of 2 exceeded"), "{error}");

    assert!(serde_json::from_str::<Trajectory<SVector<f64, 2>, 2>>(r#"{"time":0.0}"#).is_err());
}

#[test]
fn orientation_setpoint_round_trips_as_xyzw() {
    let setpoint = Setpoint::new(
        WireOrientation(UnitQuaternion::identity()),
        Vector3::new(0.0, 0.0, 0.1),
        Vector3::new(0.0, -0.5, 0.0),
    );
    let json = serde_json::to_string(&setpoint).unwrap();
    assert_eq!(
        json,
        r#"{"position":[0.0,0.0,0.0,1.0],"velocity":[0.0,0.0,0.1],"acceleration":[0.0,-0.5,0.0]}"#
    );
    assert_eq!(
        serde_json::from_str::<Setpoint<WireOrientation>>(&json).unwrap(),
        setpoint
    );
}

#[test]
fn orientation_read_off_a_link_must_be_unit_length() {
    let read = |orientation: &str| {
        serde_json::from_str::<Setpoint<WireOrientation>>(&format!(
            r#"{{"position":{orientation},"velocity":[0.0,0.0,0.0],"acceleration":[0.0,0.0,0.0]}}"#
        ))
    };
    // A quaternion that is not unit length would scale every vector it rotates: refused, not
    // normalized, exactly as a segment's constructor refuses it.
    for stretched in [
        "[0.0,0.0,0.0,2.0]",
        "[0.0,0.0,0.0,0.0]",
        "[1e200,1e200,0.0,0.0]",
        "[0.0,0.0,0.0,5e-324]",
        "[0.0,0.0,0.0,1e308]",
    ] {
        let error = read(stretched).unwrap_err();
        assert!(
            error.to_string().contains("parameter is outside its valid range"),
            "{stretched}: {error}"
        );
    }
    // Within the tolerance of a long chain of products, it is read exactly as written.
    let drifted = read("[0.0,0.0,0.0,1.000000001]").unwrap();
    assert_eq!(drifted.position.0.w, 1.000_000_001);
    assert!(read("[0.0,0.0,1.0]").is_err());

    let extra =
        r#"{"position":[0.0,0.0,0.0,1.0],"velocity":[0.0,0.0,0.0],"acceleration":[0.0,0.0,0.0],"jerk":[0.0,0.0,0.0]}"#;
    let error = serde_json::from_str::<Setpoint<WireOrientation>>(extra).unwrap_err();
    assert!(error.to_string().contains("unknown field `jerk`"), "{error}");
}

#[test]
fn mission_is_a_sequence_of_waypoints_and_round_trips() {
    let mission = Mission::<SVector<f64, 2>, 4>::from_waypoints(&[
        Waypoint::builder(Vector2::new(10.0, 0.0), 0.5)
            .hold_time(2.0)
            .build()
            .unwrap(),
        Waypoint::new(Vector2::new(10.0, 10.0), 0.5).unwrap(),
    ])
    .unwrap();
    let json = serde_json::to_string(&mission).unwrap();
    assert!(json.starts_with(r#"[{"configuration":[10.0,0.0],"#), "{json}");
    assert_eq!(
        serde_json::from_str::<Mission<SVector<f64, 2>, 4>>(&json).unwrap(),
        mission
    );
    assert_eq!(
        serde_json::to_string(&Mission::<SVector<f64, 2>, 4>::new()).unwrap(),
        "[]"
    );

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
    let error = serde_json::from_str::<Mission<SVector<f64, 2>, 4>>(bad_radius).unwrap_err();
    assert!(
        error.to_string().contains("parameter is outside its valid range"),
        "{error}"
    );
    let misspelled = r#"[{"configuration":[0.0,0.0],"acceptance_radius":1.0,"hold_tme":5.0}]"#;
    let error = serde_json::from_str::<Mission<SVector<f64, 2>, 4>>(misspelled).unwrap_err();
    assert!(error.to_string().contains("unknown field `hold_tme`"), "{error}");

    // The capacity is checked, and the error names the waypoint that didn't fit.
    let waypoint = Waypoint::new(Vector2::new(1.0, 2.0), 0.1).unwrap();
    let too_many = serde_json::to_string(&[waypoint; 3]).unwrap();
    let error = serde_json::from_str::<Mission<SVector<f64, 2>, 2>>(&too_many).unwrap_err();
    assert!(
        error.to_string().starts_with("waypoint 2: capacity of 2 exceeded"),
        "{error}"
    );

    assert!(serde_json::from_str::<Mission<SVector<f64, 2>, 2>>(r#"{"configuration":[0.0,0.0]}"#).is_err());
}

#[test]
fn works_in_f32() {
    let waypoint = Waypoint::new(SVector::<f32, 6>::repeat(0.25), 0.01).unwrap();
    let json = serde_json::to_string(&waypoint).unwrap();
    assert_eq!(
        serde_json::from_str::<Waypoint<SVector<f32, 6>>>(&json).unwrap(),
        waypoint
    );
}

proptest! {
    /// Any trajectory reads back bit for bit: JSON writes the shortest decimal that parses back
    /// to the same float, given serde_json's `float_roundtrip` feature.
    #[test]
    fn any_trajectory_round_trips(
        samples in proptest::collection::vec((0.0..1.0e3_f64, finite_vector(), finite_vector()), 0..8),
    ) {
        let mut trajectory = Trajectory::<SVector<f64, 3>, 8>::new();
        let mut time = 0.0;
        for (gap, position, velocity) in samples {
            time += gap + 1e-3;
            trajectory.push(TrajectoryPoint::new(time, Setpoint::new(position, velocity, SVector::zeros()))).unwrap();
        }
        let json = serde_json::to_string(&trajectory).unwrap();
        prop_assert_eq!(serde_json::from_str::<Trajectory<SVector<f64, 3>, 8>>(&json).unwrap(), trajectory);
    }

    /// Any orientation setpoint reads back bit for bit.
    #[test]
    fn any_orientation_setpoint_round_trips(
        axis in finite_vector().prop_filter("a rotation axis", |axis| axis.norm() > 1e-3),
        angle in -core::f64::consts::PI..core::f64::consts::PI,
        angular_velocity in finite_vector(),
        angular_acceleration in finite_vector(),
    ) {
        let orientation = WireOrientation(UnitQuaternion::from_axis_angle(&Unit::new_normalize(axis), angle));
        let setpoint = Setpoint::new(orientation, angular_velocity, angular_acceleration);
        let json = serde_json::to_string(&setpoint).unwrap();
        let read = serde_json::from_str::<Setpoint<WireOrientation>>(&json).unwrap();
        prop_assert_eq!(read, setpoint);
    }

    /// Any mission reads back bit for bit, optional fields included.
    #[test]
    fn any_mission_round_trips(
        waypoints in proptest::collection::vec(
            (finite_vector(), 1.0e-6..1.0e3_f64, proptest::option::of(1.0e-6..1.0e3_f64), 0.0..1.0e3_f64),
            0..8,
        ),
    ) {
        let mut mission = Mission::<SVector<f64, 3>, 8>::new();
        for (configuration, radius, speed, hold_time) in waypoints {
            let mut builder = Waypoint::builder(configuration, radius).hold_time(hold_time);
            if let Some(speed) = speed {
                builder = builder.speed(speed);
            }
            mission.push(builder.build().unwrap()).unwrap();
        }
        let json = serde_json::to_string(&mission).unwrap();
        prop_assert_eq!(serde_json::from_str::<Mission<SVector<f64, 3>, 8>>(&json).unwrap(), mission);
    }
}

#[test]
fn vehicle_contracts_round_trip_and_reject_unknown_fields() {
    let pursuer = VehicleState::new(Vector2::new(1.0, 2.0), Vector2::new(300.0, 0.0));
    let target = VehicleState::new(Vector2::new(5000.0, 100.0), Vector2::new(-100.0, 20.0));
    let engagement = Engagement::new(pursuer, target, Vector2::new(0.0, 9.81));
    let json = serde_json::to_string(&engagement).unwrap();
    assert_eq!(serde_json::from_str::<Engagement<f64, 2>>(&json).unwrap(), engagement);
    assert!(
        serde_json::from_str::<Engagement<f64, 2>>(
            r#"{"pursuer":{"position":[0.0,0.0],"velocity":[0.0,0.0]},"target":{"position":[0.0,0.0],"velocity":[0.0,0.0]},"target_acceleration":[0.0,0.0],"extra":1}"#
        )
        .is_err()
    );

    let command = AccelerationSetpoint::new(Vector2::new(12.5, -3.0));
    let cmd_json = serde_json::to_string(&command).unwrap();
    assert_eq!(
        serde_json::from_str::<AccelerationSetpoint<f64, 2>>(&cmd_json).unwrap(),
        command
    );
    assert!(serde_json::from_str::<AccelerationSetpoint<f64, 2>>(r#"{"acceleration":[1.0,2.0],"bad":true}"#).is_err());

    let base_json = serde_json::to_string(&AugmentationBase::Pure).unwrap();
    assert_eq!(
        serde_json::from_str::<AugmentationBase>(&base_json).unwrap(),
        AugmentationBase::Pure
    );

    let pose = Pose2::new(Vector2::new(10.0, -5.0), 0.75);
    let pose_json = serde_json::to_string(&pose).unwrap();
    assert_eq!(serde_json::from_str::<Pose2<f64>>(&pose_json).unwrap(), pose);
    assert!(serde_json::from_str::<Pose2<f64>>(r#"{"position":[0.0,0.0],"course":0.0,"heading":0.0}"#).is_err());

    for word in DubinsWord::ALL {
        let word_json = serde_json::to_string(&word).unwrap();
        assert_eq!(serde_json::from_str::<DubinsWord>(&word_json).unwrap(), word);
    }

    let offset = FormationOffset::new(-20.0, 15.0);
    let offset_json = serde_json::to_string(&offset).unwrap();
    assert_eq!(
        serde_json::from_str::<FormationOffset<f64>>(&offset_json).unwrap(),
        offset
    );
    assert!(serde_json::from_str::<FormationOffset<f64>>(r#"{"along":0.0,"across":0.0,"up":0.0}"#).is_err());

    let leader = LeaderState::new(target, 0.5, 0.1);
    let leader_json = serde_json::to_string(&leader).unwrap();
    assert_eq!(serde_json::from_str::<LeaderState<f64>>(&leader_json).unwrap(), leader);

    let formation = FormationState::new(pursuer, leader);
    let formation_json = serde_json::to_string(&formation).unwrap();
    assert_eq!(
        serde_json::from_str::<FormationState<f64>>(&formation_json).unwrap(),
        formation
    );
}
