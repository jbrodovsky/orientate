//! Formation guidance with both `LeaderFollower` and `CourseLeaderFollower`.
//!
//! A leader flies straight and then turns at a steady rate. One wingman tracks a left-hand slot
//! with `LeaderFollower` on a double integrator (position, velocity and centripetal acceleration
//! feedforward), and a second wingman steers onto a right-hand lane at constant speed with
//! `CourseLeaderFollower` on a unicycle.
//!
//! Run it with `cargo run -p orientate-examples --example formation`. Add `-- --figure` to redraw
//! `docs/examples/figures/formation.svg` and `formation_error.svg`. It fails if `LeaderFollower`
//! loses its 2D slot or `CourseLeaderFollower` fails to converge onto its lane.

use std::error::Error;

use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::VehicleState;
use orientate::vehicle::formation::{
    CourseLeaderFollower, FormationOffset, FormationState, LeaderFollower, LeaderState,
};
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require, tracking_command};
use orientate_examples::plant::DoubleIntegrator;
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

/// The simulation time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The leader's ground speed, in m/s.
const LEADER_SPEED: f64 = 5.0;
/// Duration of the initial straight leg, in seconds.
const STRAIGHT_DURATION: f64 = 25.0;
/// Total simulation duration, in seconds.
const TOTAL_DURATION: f64 = 45.0;
/// Leader turn rate after the straight leg, in rad/s.
const TURN_RATE: f64 = 0.08;

/// Writes the plan-view and error SVG figures for the formation guide page.
fn draw_figures(
    leader_track: Vec<(f64, f64)>,
    vel_wing_track: Vec<(f64, f64)>,
    course_wing_track: Vec<(f64, f64)>,
    vel_error_trace: Vec<(f64, f64)>,
    course_cross_track_trace: Vec<(f64, f64)>,
) -> Result<(), Box<dyn Error>> {
    let plan = Figure::new("first axis (m)", "second axis (m)")
        .equal_axes()
        .legend(Corner::UpperLeft)
        .dashed("leader", Color::Grey, leader_track)
        .line("LeaderFollower (left slot)", Color::Blue, vel_wing_track)
        .line("CourseLeaderFollower (right lane)", Color::Orange, course_wing_track);
    println!("wrote {}", plan.save("formation")?.display());

    let errors = Figure::new("time (s)", "error (m)")
        .legend(Corner::UpperRight)
        .line("LeaderFollower (2D slot)", Color::Blue, vel_error_trace)
        .line(
            "CourseLeaderFollower (cross-track)",
            Color::Orange,
            course_cross_track_trace,
        );
    println!("wrote {}", save_panels("formation_error", &[errors])?.display());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;

    // --8<-- [start:laws]
    let mut velocity_wing = LeaderFollower::new(FormationOffset::new(-12.0, 10.0), 1.0)?;
    let mut course_wing = CourseLeaderFollower::new(FormationOffset::new(-12.0, -10.0), 15.0)?;
    // --8<-- [end:laws]

    let calm = Vector2::zeros();
    let autopilot = HeadingAutopilot::new(6.0)?;
    let mut leader = Unicycle::new(Vector2::zeros(), 0.0, LEADER_SPEED, 1.0)?;
    let mut integrator_wing = DoubleIntegrator::new(Vector2::new(-20.0, 18.0))?;
    // Constant-speed wingman starts laterally off its (-12, -10) lane at the same along-track x.
    let mut unicycle_wing = Unicycle::new(Vector2::new(-12.0, -24.0), 0.0, LEADER_SPEED, 0.8)?;

    let mut leader_track = Vec::new();
    let mut vel_wing_track = Vec::new();
    let mut course_wing_track = Vec::new();
    let mut vel_error_trace = Vec::new();
    let mut course_cross_track_trace = Vec::new();

    let steps = 4500_u32;
    for step in 0..steps {
        let time = f64::from(step) * TIME_STEP;
        let leader_turn = if time >= STRAIGHT_DURATION { TURN_RATE } else { 0.0 };
        let leader_state = LeaderState::new(leader.vehicle_state(&calm), leader.heading(), leader_turn);

        // --8<-- [start:step]
        let integrator_state = VehicleState::new(*integrator_wing.position(), *integrator_wing.velocity());
        let vel_setpoint = velocity_wing.update(&FormationState::new(integrator_state, leader_state), TIME_STEP)?;
        let course_setpoint = course_wing.update(
            &FormationState::new(unicycle_wing.vehicle_state(&calm), leader_state),
            TIME_STEP,
        )?;
        // --8<-- [end:step]

        let vel_ref = velocity_wing.reference(&leader_state)?;
        let course_ref = course_wing.reference(&leader_state)?;
        let vel_err = (integrator_wing.position() - vel_ref.position).norm();
        let lane_normal = Vector2::new(-course_ref.course.sin(), course_ref.course.cos());
        let course_cross_track = (unicycle_wing.position() - course_ref.position).dot(&lane_normal).abs();

        leader_track.push((leader.position().x, leader.position().y));
        vel_wing_track.push((integrator_wing.position().x, integrator_wing.position().y));
        course_wing_track.push((unicycle_wing.position().x, unicycle_wing.position().y));
        vel_error_trace.push((time, vel_err));
        course_cross_track_trace.push((time, course_cross_track));

        let accel = tracking_command(&vel_setpoint, integrator_wing.position(), integrator_wing.velocity());
        integrator_wing.step(&accel, TIME_STEP)?;

        let wing_turn = autopilot.turn_rate(&course_setpoint, unicycle_wing.heading())?;
        unicycle_wing.step(wing_turn, &calm, TIME_STEP)?;

        leader.step(leader_turn, &calm, TIME_STEP)?;
    }

    let max_err_in = |trace: &[(f64, f64)], start: f64, end: f64| -> f64 {
        trace
            .iter()
            .filter(|(t, _)| *t >= start && *t < end)
            .map(|(_, e)| *e)
            .fold(0.0_f64, f64::max)
    };
    let vel_straight = max_err_in(&vel_error_trace, 20.0, STRAIGHT_DURATION);
    let vel_turn = max_err_in(&vel_error_trace, 35.0, TOTAL_DURATION);
    let course_straight = max_err_in(&course_cross_track_trace, 20.0, STRAIGHT_DURATION);
    let course_turn = max_err_in(&course_cross_track_trace, 35.0, TOTAL_DURATION);

    println!("{:<24}{:<20}{:>16}{:>14}", "law", "metric", "straight (m)", "turn (m)");
    println!(
        "{:<24}{:<20}{:>16.3}{:>14.3}",
        "LeaderFollower", "2D slot error", vel_straight, vel_turn
    );
    println!(
        "{:<24}{:<20}{:>16.3}{:>14.3}",
        "CourseLeaderFollower", "lane cross-track", course_straight, course_turn
    );

    if options.figure {
        draw_figures(
            leader_track,
            vel_wing_track,
            course_wing_track,
            vel_error_trace,
            course_cross_track_trace,
        )?;
    }

    require(
        vel_straight < 0.05,
        "LeaderFollower holds its straight-leg slot within 0.05 m",
    )?;
    require(vel_turn < 0.1, "LeaderFollower holds its turning slot within 0.1 m")?;
    require(
        course_straight < 0.1,
        "CourseLeaderFollower converges to its straight lane within 0.1 m",
    )?;
    require(
        course_turn < 5.0,
        "CourseLeaderFollower keeps cross-track error bounded in the turn",
    )?;
    Ok(())
}
