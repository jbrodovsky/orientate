//! Closed-loop tests for leader-follower formation guidance on straight and turning trajectories.

use core::f64::consts::PI;
use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::formation::{
    CourseLeaderFollower, FormationOffset, FormationState, LeaderFollower, LeaderState,
};
use orientate_examples::plant::DoubleIntegrator;
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

#[test]
fn v_formation_double_integrators_track_turning_leader() {
    let time_step = 0.02;
    let speed = 8.0;
    let turn_rate = 0.1;
    let mut leader_vehicle = Unicycle::new(Vector2::zeros(), 0.0, speed, 1.0).unwrap();
    let calm = Vector2::zeros();

    let offsets = [FormationOffset::new(-15.0, 15.0), FormationOffset::new(-15.0, -15.0)];
    let mut laws = [
        LeaderFollower::new(offsets[0], 2.0).unwrap(),
        LeaderFollower::new(offsets[1], 2.0).unwrap(),
    ];
    let mut wingmen = [
        DoubleIntegrator::new(Vector2::new(-30.0, 30.0)).unwrap(),
        DoubleIntegrator::new(Vector2::new(-30.0, -30.0)).unwrap(),
    ];

    for _ in 0..1500 {
        let leader = LeaderState::new(leader_vehicle.vehicle_state(&calm), leader_vehicle.heading(), turn_rate);
        let leader_accel = Vector2::new(-leader.vehicle.velocity.y, leader.vehicle.velocity.x) * turn_rate;
        for ((law, wingman), _offset) in laws.iter_mut().zip(wingmen.iter_mut()).zip(offsets) {
            let follower_state = VehicleState::new(*wingman.position(), *wingman.velocity());
            let setpoint = law
                .update(&FormationState::new(follower_state, leader), time_step)
                .unwrap();
            let accel = leader_accel + setpoint.acceleration + (setpoint.velocity - wingman.velocity()) * 4.0;
            wingman.step(&accel, time_step).unwrap();
        }
        leader_vehicle.step(turn_rate, &calm, time_step).unwrap();
    }

    let final_leader = LeaderState::new(leader_vehicle.vehicle_state(&calm), leader_vehicle.heading(), turn_rate);
    for (law, wingman) in laws.iter().zip(wingmen.iter()) {
        let reference = law.reference(&final_leader).unwrap();
        let error = (wingman.position() - reference.position).norm();
        assert!(error < 0.05, "wingman position error {error} m");
    }
}

#[test]
fn course_leader_follower_converges_on_straight_and_circular_tracks() {
    let time_step = 0.01;
    let speed: f64 = 5.0;
    let calm = Vector2::zeros();
    let autopilot = HeadingAutopilot::new(8.0).unwrap();

    // Straight track convergence from 25 m off the wingman's lane.
    let mut leader_vehicle = Unicycle::new(Vector2::zeros(), 0.0, speed, 1.0).unwrap();
    let mut follower_vehicle = Unicycle::new(Vector2::new(-10.0, 40.0), 0.2, speed, 1.0).unwrap();
    let mut law = CourseLeaderFollower::new(FormationOffset::new(-10.0, 15.0), 20.0).unwrap();

    for _ in 0..4000 {
        let leader = LeaderState::new(leader_vehicle.vehicle_state(&calm), leader_vehicle.heading(), 0.0);
        let state = FormationState::new(follower_vehicle.vehicle_state(&calm), leader);
        let setpoint = law.update(&state, time_step).unwrap();
        let turn_rate = autopilot.turn_rate(&setpoint, follower_vehicle.heading()).unwrap();
        follower_vehicle.step(turn_rate, &calm, time_step).unwrap();
        leader_vehicle.step(0.0, &calm, time_step).unwrap();
    }
    let final_leader = LeaderState::new(leader_vehicle.vehicle_state(&calm), leader_vehicle.heading(), 0.0);
    let reference = law.reference(&final_leader).unwrap();
    let normal = Vector2::new(-reference.course.sin(), reference.course.cos());
    let cross_track = (follower_vehicle.position() - reference.position).dot(&normal).abs();
    assert!(cross_track < 0.05, "straight cross-track error {cross_track} m");

    // Circular orbit tracking (omega_L = 0.05 rad/s, radius = 100 m; wingman outside by 10 m).
    let turn_rate = 0.05;
    let mut orbit_leader = Unicycle::new(Vector2::new(100.0, 0.0), PI / 2.0, speed, 1.0).unwrap();
    let mut orbit_follower = Unicycle::new(Vector2::new(125.0, 0.0), PI / 2.0, 5.5, 1.0).unwrap();
    let mut orbit_law = CourseLeaderFollower::new(FormationOffset::new(0.0, -10.0), 15.0).unwrap();
    for _ in 0..6000 {
        let leader = LeaderState::new(orbit_leader.vehicle_state(&calm), orbit_leader.heading(), turn_rate);
        let state = FormationState::new(orbit_follower.vehicle_state(&calm), leader);
        let setpoint = orbit_law.update(&state, time_step).unwrap();
        let cmd_rate = autopilot.turn_rate(&setpoint, orbit_follower.heading()).unwrap();
        orbit_follower.step(cmd_rate, &calm, time_step).unwrap();
        orbit_leader.step(turn_rate, &calm, time_step).unwrap();
    }
    let final_orbit_leader = LeaderState::new(orbit_leader.vehicle_state(&calm), orbit_leader.heading(), turn_rate);
    let orbit_ref = orbit_law.reference(&final_orbit_leader).unwrap();
    let orbit_normal = Vector2::new(-orbit_ref.course.sin(), orbit_ref.course.cos());
    let orbit_cross_track = (orbit_follower.position() - orbit_ref.position)
        .dot(&orbit_normal)
        .abs();
    assert!(orbit_cross_track < 0.7, "orbit cross-track error {orbit_cross_track} m");
    // Converged from 15 m initial offset down to sub-meter error (the small residual comes from
    // along-track phase shift projecting onto the flat virtual-leader tangent line).
    let orbit_radius_error = (orbit_follower.position().norm() - 110.0).abs();
    assert!(orbit_radius_error < 0.6, "orbit radius error {orbit_radius_error} m");

    // Starting on the exact virtual-leader slot holds the orbit cleanly with near-zero error.
    let mut steady_leader = Unicycle::new(Vector2::new(100.0, 0.0), PI / 2.0, speed, 1.0).unwrap();
    let mut steady_follower = Unicycle::new(Vector2::new(110.0, 0.0), PI / 2.0, 5.5, 1.0).unwrap();
    let mut steady_law = CourseLeaderFollower::new(FormationOffset::new(0.0, -10.0), 15.0).unwrap();
    for _ in 0..6000 {
        let leader = LeaderState::new(steady_leader.vehicle_state(&calm), steady_leader.heading(), turn_rate);
        let state = FormationState::new(steady_follower.vehicle_state(&calm), leader);
        let setpoint = steady_law.update(&state, time_step).unwrap();
        let cmd_rate = autopilot.turn_rate(&setpoint, steady_follower.heading()).unwrap();
        steady_follower.step(cmd_rate, &calm, time_step).unwrap();
        steady_leader.step(turn_rate, &calm, time_step).unwrap();
    }
    let steady_leader_state = LeaderState::new(steady_leader.vehicle_state(&calm), steady_leader.heading(), turn_rate);
    let steady_ref = steady_law.reference(&steady_leader_state).unwrap();
    let steady_error = (steady_follower.position() - steady_ref.position).norm();
    assert!(steady_error < 0.05, "steady orbit slot error {steady_error} m");
}
