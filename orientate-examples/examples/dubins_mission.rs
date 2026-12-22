//! Plans a Dubins path and flies a leader unicycle with a wingman following in formation.
//!
//! Run it with `cargo run -p orientate-examples --example dubins_mission`.

use std::error::Error;

use core::f64::consts::PI;
use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::dubins::{DubinsPath, Pose2};
use orientate::vehicle::formation::{CourseLeaderFollower, FormationOffset, FormationState, LeaderState};
use orientate::vehicle::path::{LineOfSight, PathState};
use orientate::vehicle::wrap_angle;
use orientate_examples::harness::{Options, require};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

fn main() -> Result<(), Box<dyn Error>> {
    let _options = Options::from_env()?;
    let time_step = 0.01;
    let speed = 5.0;
    let max_turn_rate = 0.25;
    let start = Pose2::new(Vector2::zeros(), 0.0);
    let goal = Pose2::new(Vector2::new(100.0, 60.0), PI * 0.75);
    let path = DubinsPath::shortest(start, goal, 25.0)?;
    let segments = path.segment_lengths();
    println!(
        "Dubins word: {:?}, total length: {:.2} m (segments: {:.2}, {:.2}, {:.2})",
        path.word(),
        path.length(),
        segments[0],
        segments[1],
        segments[2]
    );

    let mut path_law = LineOfSight::new(15.0)?;
    let mut wingman_law = CourseLeaderFollower::new(FormationOffset::new(-12.0, -10.0), 15.0)?;
    let autopilot = HeadingAutopilot::new(6.0)?;
    let calm = Vector2::zeros();

    let mut leader = Unicycle::new(start.position, start.course, speed, max_turn_rate)?;
    let mut wingman = Unicycle::new(Vector2::new(-15.0, -18.0), start.course, speed, 0.5)?;
    let mut leader_turn_rate = 0.0;

    for step in 0..10_000_u32 {
        let leader_state = LeaderState::new(leader.vehicle_state(&calm), leader.heading(), leader_turn_rate);
        let wing_setpoint = wingman_law.update(
            &FormationState::new(wingman.vehicle_state(&calm), leader_state),
            time_step,
        )?;
        let wing_turn = autopilot.turn_rate(&wing_setpoint, wingman.heading())?;
        wingman.step(wing_turn, &calm, time_step)?;

        let path_state = PathState::new(&leader.vehicle_state(&calm), &path)?;
        let leader_setpoint = path_law.update(&path_state, time_step)?;
        leader_turn_rate = autopilot
            .turn_rate(&leader_setpoint, leader.heading())?
            .clamp(-max_turn_rate, max_turn_rate);
        leader.step(leader_turn_rate, &calm, time_step)?;

        let dist_to_goal = (leader.position() - goal.position).norm();
        if step % 500 == 0 || dist_to_goal < 1.0 {
            let reference = wingman_law.reference(&leader_state)?;
            let wing_err = (wingman.position() - reference.position).norm();
            println!(
                "t = {:5.2} s | leader dist to goal = {:6.2} m | heading err = {:5.2} deg | wingman slot err = {:5.2} m",
                f64::from(step) * time_step,
                dist_to_goal,
                wrap_angle(leader.heading() - goal.course).abs().to_degrees(),
                wing_err
            );
        }
        if dist_to_goal < 1.0 {
            break;
        }
    }
    let final_dist = (leader.position() - goal.position).norm();
    require(final_dist < 1.5, "leader reaches the Dubins goal position")?;
    Ok(())
}
