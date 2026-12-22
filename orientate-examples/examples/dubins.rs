//! Shortest Dubins paths between planar poses, followed by a unicycle.
//!
//! Plans a CSC path and a tight-turn CCC path with `DubinsPath::shortest`, samples curvature
//! along arc length to verify $|\kappa| \le 1/\rho$, and steers a unicycle along the CSC path
//! using `LineOfSight`.
//!
//! Run it with `cargo run -p orientate-examples --example dubins`. Add `-- --figure` to redraw
//! `docs/examples/figures/dubins.svg` and `dubins_curvature.svg`. It fails if any sample breaks
//! the curvature bound or the unicycle misses the goal pose.

use std::error::Error;

use core::f64::consts::PI;
use nalgebra::Vector2;
use orientate::Guidance;
use orientate::vehicle::dubins::{DubinsPath, Pose2};
use orientate::vehicle::path::{LineOfSight, PathState};
use orientate::vehicle::wrap_angle;
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require};
use orientate_examples::vehicle::{HeadingAutopilot, Unicycle};

/// The simulation time step, in seconds.
const TIME_STEP: f64 = 0.01;
/// The unicycle's speed, in m/s.
const SPEED: f64 = 5.0;
/// The unicycle's turn-rate limit, in rad/s (minimum turn radius 20 m).
const MAX_TURN_RATE: f64 = 0.25;
/// The planned minimum turn radius $\rho$, in meters (leaves margin over 20 m).
const TURN_RADIUS: f64 = 25.0;
/// Number of arc-length samples used to inspect and draw the path.
const PATH_SAMPLES: u32 = 300;

/// Writes the plan-view and curvature SVG figures for the Dubins guide page.
fn draw_figures(
    start: Pose2<f64>,
    goal: Pose2<f64>,
    path_length: f64,
    max_curvature: f64,
    planned_xy: Vec<(f64, f64)>,
    track: Vec<(f64, f64)>,
    curvature_trace: Vec<(f64, f64)>,
) -> Result<(), Box<dyn Error>> {
    let plan = Figure::new("first axis (m)", "second axis (m)")
        .equal_axes()
        .legend(Corner::UpperLeft)
        .dashed("planned Dubins path", Color::Grey, planned_xy)
        .line("unicycle (LOS)", Color::Blue, track)
        .dots(
            "start and goal",
            Color::Black,
            [(start.position.x, start.position.y), (goal.position.x, goal.position.y)],
        );
    println!("wrote {}", plan.save("dubins")?.display());

    let curvature = Figure::new("arc length (m)", "curvature (1/m)")
        .legend(Corner::LowerLeft)
        .dashed(
            "±1/rho limit",
            Color::Red,
            [(0.0, max_curvature), (path_length, max_curvature)],
        )
        .dashed("", Color::Red, [(0.0, -max_curvature), (path_length, -max_curvature)])
        .line("path curvature", Color::Blue, curvature_trace);
    println!("wrote {}", save_panels("dubins_curvature", &[curvature])?.display());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;

    // --8<-- [start:plan]
    let start = Pose2::new(Vector2::zeros(), 0.0);
    let goal = Pose2::new(Vector2::new(100.0, 60.0), 0.75 * PI);
    let path = DubinsPath::shortest(start, goal, TURN_RADIUS)?;

    // Tight turn: goals closer than 4 * rho can take a CCC word (three arcs).
    let tight_goal = Pose2::new(Vector2::new(15.0, 0.0), PI);
    let tight_path = DubinsPath::shortest(start, tight_goal, TURN_RADIUS)?;
    // --8<-- [end:plan]

    let max_curvature = 1.0 / TURN_RADIUS;
    let mut planned_xy = Vec::new();
    let mut curvature_trace = Vec::new();
    let mut peak_curvature = 0.0_f64;
    for step in 0..=PATH_SAMPLES {
        let arc_length = path.length() * f64::from(step) / f64::from(PATH_SAMPLES);
        let (pose, curvature) = path.sample(arc_length)?;
        planned_xy.push((pose.position.x, pose.position.y));
        curvature_trace.push((arc_length, curvature));
        peak_curvature = peak_curvature.max(curvature.abs());
    }

    // --8<-- [start:follow]
    let mut law = LineOfSight::new(15.0)?;
    let autopilot = HeadingAutopilot::new(6.0)?;
    let calm = Vector2::zeros();
    let mut vehicle = Unicycle::new(start.position, start.course, SPEED, MAX_TURN_RATE)?;
    let mut track = Vec::new();
    let mut min_goal_distance = f64::INFINITY;
    let mut arrival_heading_error = f64::INFINITY;
    for _ in 0..10_000_u32 {
        track.push((vehicle.position().x, vehicle.position().y));
        let state = PathState::new(&vehicle.vehicle_state(&calm), &path)?;
        let setpoint = law.update(&state, TIME_STEP)?;
        let turn_rate = autopilot
            .turn_rate(&setpoint, vehicle.heading())?
            .clamp(-MAX_TURN_RATE, MAX_TURN_RATE);
        vehicle.step(turn_rate, &calm, TIME_STEP)?;
        let distance = (vehicle.position() - goal.position).norm();
        if distance < min_goal_distance {
            min_goal_distance = distance;
            arrival_heading_error = wrap_angle(vehicle.heading() - goal.course).abs();
        }
        if distance < 1.0 {
            break;
        }
    }
    // --8<-- [end:follow]

    let [seg0, seg1, seg2] = path.segment_lengths();
    let [tight0, tight1, tight2] = tight_path.segment_lengths();
    println!("{:<10}{:<28}{:>12}{:>26}", "case", "word", "length (m)", "segments (m)");
    println!(
        "{:<10}{:<28}{:>12.2}{:>8.2}, {:>7.2}, {:>7.2}",
        "standard",
        format!("{:?}", path.word()),
        path.length(),
        seg0,
        seg1,
        seg2,
    );
    println!(
        "{:<10}{:<28}{:>12.2}{:>8.2}, {:>7.2}, {:>7.2}",
        "tight",
        format!("{:?}", tight_path.word()),
        tight_path.length(),
        tight0,
        tight1,
        tight2,
    );
    println!(
        "arrival: {min_goal_distance:.2} m off goal, heading error {:.2} deg, peak |kappa| = {peak_curvature:.4} 1/m",
        arrival_heading_error.to_degrees()
    );

    if options.figure {
        draw_figures(
            start,
            goal,
            path.length(),
            max_curvature,
            planned_xy,
            track,
            curvature_trace,
        )?;
    }

    require(
        (seg0 + seg1 + seg2 - path.length()).abs() < 1e-12,
        "segment lengths sum to total path length",
    )?;
    require(
        peak_curvature <= max_curvature + 1e-12,
        "sampled curvature stays within 1/rho",
    )?;
    require(
        min_goal_distance < 1.5,
        "the unicycle arrives within 1.5 m of the goal position",
    )?;
    require(
        arrival_heading_error.to_degrees() < 10.0,
        "the unicycle arrives within 10 deg of the goal course",
    )?;
    Ok(())
}
