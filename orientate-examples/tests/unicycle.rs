//! Closed-loop checks of the path-following laws on the kinematic unicycle.
//!
//! A law reads the unicycle's `PathState`, a heading autopilot turns its course setpoint into a
//! turn rate, and the unicycle moves through a drifting medium. LOS converges at the rate its
//! closed form predicts, ILOS removes the steady cross-track error that a constant current
//! leaves under LOS, every law settles onto lines and orbits, and a `Sequencer` walks a mission
//! with a loiter for a number of turns.

use core::f64::consts::{PI, TAU};
use nalgebra::{SVector, Vector2};
use orientate::vehicle::dubins::{DubinsPath, Pose2};
use orientate::vehicle::path::{
    CourseSetpoint, IntegralLineOfSight, Line, LineOfSight, Loiter, LoiterLimit, Orbit, Path, PathState, PurePursuit,
    VectorField,
};
use orientate::vehicle::{Turn, wrap_angle};
use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
use orientate_examples::metrics::{CrossTrackMetrics, WaypointTimes};
use orientate_examples::vehicle::{ConstantDrift, Drift, GustingDrift, HeadingAutopilot, Unicycle};

/// The speed through the water used throughout, in m/s.
const SPEED: f64 = 5.0;

/// The time step of every run, in seconds.
const TIME_STEP: f64 = 0.01;

/// A unicycle at `position` and `heading`, at [`SPEED`], turning at up to 1 rad/s.
fn vehicle_at(position: Vector2<f64>, heading: f64) -> Result<Unicycle<f64>, GuidanceError> {
    Unicycle::new(position, heading, SPEED, 1.0)
}

/// Flies a law along a path for `steps` steps of [`TIME_STEP`] from time zero, and returns the
/// cross-track error at every step as `(time, error)`, before the step.
fn follow<G, P, D>(
    law: &mut G,
    path: &P,
    drift: &D,
    vehicle: &mut Unicycle<f64>,
    steps: u32,
) -> Result<Vec<(f64, f64)>, GuidanceError>
where
    G: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>>,
    P: Path<Scalar = f64>,
    D: Drift<Scalar = f64>,
{
    let autopilot = HeadingAutopilot::new(10.0)?;
    let mut trace = Vec::new();
    for step in 0..steps {
        let time = f64::from(step) * TIME_STEP;
        let drift_velocity = drift.velocity(time)?;
        let state = PathState::new(&vehicle.vehicle_state(&drift_velocity), path)?;
        trace.push((time, state.cross_track_error()));
        let setpoint = law.update(&state, TIME_STEP)?;
        let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading())?;
        vehicle.step(turn_rate, &drift_velocity, TIME_STEP)?;
    }
    Ok(trace)
}

/// The largest $|e|$ in a trace from `from` seconds on.
fn max_error_after(trace: &[(f64, f64)], from: f64) -> f64 {
    trace
        .iter()
        .filter(|(time, _)| *time >= from)
        .map(|(_, error)| error.abs())
        .fold(0.0, f64::max)
}

/// The cross-track error at the end of a trace.
fn final_error(trace: &[(f64, f64)]) -> f64 {
    trace.last().map_or(f64::NAN, |(_, error)| *error)
}

/// The closed form of LOS convergence onto a line, for a vehicle holding the commanded course:
/// $\dot{e} = -U e / \sqrt{e^2 + \Delta^2}$ separates into $F(e(t)) = F(e_0) - U t$ with
/// $F(e) = \sqrt{e^2 + \Delta^2} - \Delta \operatorname{asinh}(\Delta / e)$ for $e > 0$. $F$ is
/// increasing, so $e(t)$ is found by bisection.
fn analytic_line_of_sight_error(initial_error: f64, lookahead: f64, time: f64) -> f64 {
    let f = |error: f64| error.hypot(lookahead) - lookahead * (lookahead / error).asinh();
    let target = f(initial_error) - SPEED * time;
    let (mut low, mut high) = (1e-300, initial_error);
    for _ in 0..200 {
        let middle = f64::midpoint(low, high);
        if f(middle) < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    f64::midpoint(low, high)
}

#[test]
fn line_of_sight_converges_at_the_analytic_rate() {
    let (lookahead, initial_error) = (20.0, 50.0);
    let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0)).unwrap();
    let mut law = LineOfSight::new(lookahead).unwrap();
    // Start on the commanded course, so the heading has no error to close first.
    let mut vehicle = vehicle_at(Vector2::new(0.0, initial_error), -(initial_error / lookahead).atan()).unwrap();
    let calm = ConstantDrift::new(Vector2::zeros()).unwrap();
    let trace = follow(&mut law, &line, &calm, &mut vehicle, 4000).unwrap();
    for (time, error) in trace.iter().step_by(100) {
        let expected = analytic_line_of_sight_error(initial_error, lookahead, *time);
        assert!(
            (error - expected).abs() < 1e-3 * initial_error,
            "at {time} s: {error} m, expected {expected} m"
        );
    }
    // Close in, the error decays with time constant Delta / U.
    let (early, late) = (trace[2500].1, trace[3500].1);
    let decay = (late / early).ln() / -10.0;
    assert!((decay - SPEED / lookahead).abs() < 0.01 * SPEED / lookahead, "{decay}");
}

#[test]
fn integral_line_of_sight_cancels_a_constant_current() {
    // A 1 m/s current across a line, toward its positive side, against 5 m/s through the water.
    let lookahead = 20.0;
    let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0)).unwrap();
    let current = ConstantDrift::new(Vector2::new(0.0, 1.0)).unwrap();
    // LOS steers the heading onto the command, so the vehicle crabs and settles where
    // U sin(arctan(e / Delta)) = w: e = Delta w / sqrt(U^2 - w^2).
    let mut line_of_sight = LineOfSight::new(lookahead).unwrap();
    let mut vehicle = vehicle_at(Vector2::zeros(), 0.0).unwrap();
    let trace = follow(&mut line_of_sight, &line, &current, &mut vehicle, 20_000).unwrap();
    let expected_offset = lookahead * 1.0 / (SPEED * SPEED - 1.0_f64).sqrt();
    assert!(
        (final_error(&trace) - expected_offset).abs() < 1e-3,
        "{}",
        final_error(&trace)
    );
    // ILOS integrates the offset away.
    let mut integral = IntegralLineOfSight::new(lookahead, 1.0).unwrap();
    let mut vehicle = vehicle_at(Vector2::zeros(), 0.0).unwrap();
    let trace = follow(&mut integral, &line, &current, &mut vehicle, 60_000).unwrap();
    assert!(final_error(&trace).abs() < 1e-3, "{}", final_error(&trace));
    // The integral supplies the crab angle: sigma e_i = Delta tan(arcsin(w / U)).
    let crab_offset = integral.integral_gain() * integral.cross_track_integral();
    assert!((crab_offset - expected_offset).abs() < 1e-2, "{crab_offset}");
}

#[test]
fn integral_line_of_sight_rides_out_gusts() {
    // Gusts across the line from a steady 0.5 m/s current up to 1.5 m/s, every 60 s.
    let lookahead = 20.0;
    let line = Line::new(Vector2::zeros(), Vector2::new(1.0, 0.0)).unwrap();
    let gusts = GustingDrift::new(Vector2::new(0.0, 0.5), Vector2::new(0.0, 1.0), 60.0).unwrap();
    let mut integral = IntegralLineOfSight::new(lookahead, 1.0).unwrap();
    let mut vehicle = vehicle_at(Vector2::zeros(), 0.0).unwrap();
    let ilos = follow(&mut integral, &line, &gusts, &mut vehicle, 60_000).unwrap();
    let mut line_of_sight = LineOfSight::new(lookahead).unwrap();
    let mut vehicle = vehicle_at(Vector2::zeros(), 0.0).unwrap();
    let los = follow(&mut line_of_sight, &line, &gusts, &mut vehicle, 60_000).unwrap();
    // Bounded and periodic once settled: the last two gust periods are alike.
    let (second_last, last) = (max_error_after(&ilos[..54000], 480.0), max_error_after(&ilos, 540.0));
    assert!((second_last - last).abs() < 0.05 * last, "{second_last} then {last}");
    // The integral cancels the mean current, so the error averages out over a period, where
    // LOS sits on the side the current pushes it to, and swings less than half as far.
    let last_period: Vec<f64> = ilos
        .iter()
        .filter(|(time, _)| *time >= 540.0)
        .map(|(_, error)| *error)
        .collect();
    let mean = last_period.iter().sum::<f64>() / f64::from(u32::try_from(last_period.len()).unwrap());
    assert!(mean.abs() < 0.1 * last, "mean {mean} m, peak {last} m");
    let los_peak = max_error_after(&los, 540.0);
    assert!(last < 0.5 * los_peak, "ILOS {last} m, LOS {los_peak} m");
    assert!(
        los.iter()
            .filter(|(time, _)| *time >= 540.0)
            .all(|(_, error)| *error > 0.0)
    );
    assert!(integral.cross_track_integral().is_finite());
}

/// Settles a law on a path from `start` for `steps` steps and returns the largest $|e|$ in the
/// last 60 s.
fn settled_error<G, P>(
    mut law: G,
    path: &P,
    start: Vector2<f64>,
    heading: f64,
    steps: u32,
) -> Result<f64, GuidanceError>
where
    G: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>>,
    P: Path<Scalar = f64>,
{
    let calm = ConstantDrift::new(Vector2::zeros())?;
    let mut vehicle = vehicle_at(start, heading)?;
    let trace = follow(&mut law, path, &calm, &mut vehicle, steps)?;
    Ok(max_error_after(&trace, f64::from(steps) * TIME_STEP - 60.0))
}

/// Every law settles from far off. ILOS gets longer: with no current to cancel, the integral it
/// wound up on the approach has to bleed off through the cross-track error.
#[test]
fn every_law_settles_onto_lines_and_orbits() {
    let line = Line::new(Vector2::new(0.0, 0.0), Vector2::new(1.0, 1.0)).unwrap();
    // 200 m off the line, heading away from it.
    let off_line = Vector2::new(200.0, -200.0) / 2.0_f64.sqrt();
    let away = -0.75 * PI;
    let orbit = Orbit::new(Vector2::new(100.0, -50.0), 100.0, Turn::Negative).unwrap();
    // 300 m outside the orbit, heading along its first axis.
    let off_orbit = Vector2::new(500.0, -50.0);
    for (name, line_error, orbit_error) in [
        (
            "LOS",
            settled_error(LineOfSight::new(30.0).unwrap(), &line, off_line, away, 30_000).unwrap(),
            settled_error(LineOfSight::new(30.0).unwrap(), &orbit, off_orbit, 0.0, 30_000).unwrap(),
        ),
        (
            "ILOS",
            settled_error(
                IntegralLineOfSight::new(30.0, 1.0).unwrap(),
                &line,
                off_line,
                away,
                90_000,
            )
            .unwrap(),
            settled_error(
                IntegralLineOfSight::new(30.0, 1.0).unwrap(),
                &orbit,
                off_orbit,
                0.0,
                90_000,
            )
            .unwrap(),
        ),
        (
            "pure pursuit",
            settled_error(PurePursuit::new(60.0).unwrap(), &line, off_line, away, 30_000).unwrap(),
            settled_error(PurePursuit::new(60.0).unwrap(), &orbit, off_orbit, 0.0, 30_000).unwrap(),
        ),
        (
            "vector field",
            settled_error(VectorField::new(1.0, 0.05).unwrap(), &line, off_line, away, 30_000).unwrap(),
            settled_error(VectorField::new(1.0, 0.05).unwrap(), &orbit, off_orbit, 0.0, 30_000).unwrap(),
        ),
    ] {
        assert!(line_error < 1e-3, "{name} on a line: {line_error}");
        assert!(orbit_error < 1e-3, "{name} on an orbit: {orbit_error}");
    }
}

#[test]
fn line_of_sight_walks_a_mission_with_a_loiter_for_turns() {
    // A 500 m square from the origin, with two turns of an 80 m orbit at the first corner and a
    // ten-minute timeout on that hold.
    let corners = [
        Vector2::new(500.0, 0.0),
        Vector2::new(500.0, 500.0),
        Vector2::new(0.0, 500.0),
        Vector2::new(0.0, 0.0),
    ];
    let mut mission = Mission::<SVector<f64, 2>, 8>::new();
    for (index, corner) in corners.into_iter().enumerate() {
        let hold_time = if index == 0 { 600.0 } else { 0.0 };
        mission
            .push(Waypoint::builder(corner, 20.0).hold_time(hold_time).build().unwrap())
            .unwrap();
    }
    let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane).unwrap();
    let mut loiter = Loiter::new(
        Orbit::new(corners[0], 80.0, Turn::Positive).unwrap(),
        LoiterLimit::Turns(2.0),
    )
    .unwrap();
    let mut law = LineOfSight::new(40.0).unwrap();
    let autopilot = HeadingAutopilot::new(10.0).unwrap();
    let calm = Vector2::zeros();
    let mut vehicle = vehicle_at(Vector2::zeros(), 0.0).unwrap();
    let mut times = WaypointTimes::new(mission.len());
    let mut leg_errors = [CrossTrackMetrics::new(); 4];
    let mut hold_ended_at = None;
    for step in 0..120_000_u32 {
        if sequencer.is_complete() {
            break;
        }
        let time = f64::from(step) * TIME_STEP;
        let position = *vehicle.position();
        let progress = sequencer.update(&position, TIME_STEP).unwrap();
        times.record(time, &progress).unwrap();
        let state = match progress {
            Progress::Moving { index, start, waypoint } => {
                let leg = Line::new(start, *waypoint.configuration()).unwrap();
                let state = PathState::new(&vehicle.vehicle_state(&calm), &leg).unwrap();
                leg_errors[index].record(state.cross_track_error()).unwrap();
                state
            }
            Progress::Holding { .. } => {
                if loiter.update(&position, TIME_STEP).unwrap().complete {
                    assert!(sequencer.end_hold());
                    hold_ended_at = Some(time);
                    // The leg changes, so the law starts afresh on the next update.
                    law.reset();
                }
                PathState::new(&vehicle.vehicle_state(&calm), loiter.orbit()).unwrap()
            }
            Progress::Complete { .. } | Progress::Aborted { .. } => break,
        };
        let setpoint = law.update(&state, TIME_STEP).unwrap();
        let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading()).unwrap();
        vehicle.step(turn_rate, &calm, TIME_STEP).unwrap();
    }
    assert!(times.is_complete(), "reached only {:?}", times.times());
    let reached = times.times();
    // The first 480 m leg takes 96 s at 5 m/s.
    assert!((reached[0] - 96.0).abs() < 1.0, "{reached:?}");
    // Two turns of the orbit take 2 * 2 pi 80 / 5 = 201 s, after flying out to it.
    let hold = hold_ended_at.unwrap() - reached[0];
    assert!(hold > 2.0 * TAU * 80.0 / SPEED && hold < 260.0, "held {hold} s");
    assert!(reached.windows(2).all(|pair| pair[0] < pair[1]), "{reached:?}");
    // Each leg ends on its line.
    for (index, errors) in leg_errors.iter().enumerate() {
        let at_arrival = errors.last_error().unwrap().abs();
        assert!(at_arrival < 0.5, "leg {index} ends {at_arrival} m off");
    }
}

#[test]
fn unicycle_follows_a_dubins_path_to_goal_pose() {
    // Min turn radius = speed / max_turn_rate = 5.0 / 0.25 = 20 m; plan with 25 m margin.
    let start = Pose2::new(Vector2::zeros(), 0.0);
    let goal = Pose2::new(Vector2::new(100.0, 60.0), PI * 0.75);
    let path = DubinsPath::shortest(start, goal, 25.0).unwrap();
    let mut law = LineOfSight::new(15.0).unwrap();
    let autopilot = HeadingAutopilot::new(6.0).unwrap();
    let calm = Vector2::zeros();
    let mut vehicle = Unicycle::new(start.position, start.course, SPEED, 0.25).unwrap();
    let mut min_goal_distance = f64::INFINITY;
    let mut arrival_heading_error = f64::INFINITY;
    for _ in 0..10_000 {
        let state = PathState::new(&vehicle.vehicle_state(&calm), &path).unwrap();
        let setpoint = law.update(&state, TIME_STEP).unwrap();
        let turn_rate = autopilot.turn_rate(&setpoint, vehicle.heading()).unwrap();
        vehicle.step(turn_rate, &calm, TIME_STEP).unwrap();
        let distance = (vehicle.position() - goal.position).norm();
        if distance < min_goal_distance {
            min_goal_distance = distance;
            arrival_heading_error = wrap_angle(vehicle.heading() - goal.course).abs();
        }
        if distance < 1.0 {
            break;
        }
    }
    assert!(min_goal_distance < 2.0, "min goal distance {min_goal_distance} m");
    assert!(
        arrival_heading_error < 0.2,
        "arrival heading error {arrival_heading_error} rad"
    );
}
