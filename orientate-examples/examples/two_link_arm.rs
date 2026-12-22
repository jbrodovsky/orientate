//! A planar 2-link arm: one joint move in two profiles, then a tour with and without stops.
//!
//! First the arm moves between two joint configurations, once along a trapezoid and once along a
//! minimum-jerk segment, both as fast as the planning limits allow. The joints move in step along
//! a straight line in joint space, which is not a straight line for the end effector.
//!
//! Then it tours four configurations, once stopping at each and once passing through on quintic
//! via points. `ViaPoints` doesn't check limits, so the example retimes the points until the
//! motion fits them.
//!
//! Every setpoint goes to a PD tracker with feedforward, and the reference and the arm are both
//! checked against the joint limits.
//!
//! Run it with `cargo run -p orientate-examples --example two_link_arm`. Add `-- --figure` to
//! redraw `two_link_arm_move.svg`, `two_link_arm_tour.svg` and `two_link_arm_path.svg` in
//! `docs/examples/figures/`. It fails if a joint limit is broken, the arm misses its goal, or
//! passing through isn't faster than stopping just as smoothly.

use std::error::Error;

use nalgebra::Vector2;
use orientate::{
    Guidance, GuidanceError, Interpolation, LinearSegment, Mission, Reference, Sampler, Setpoint, SwitchingRule,
    Trajectory, TrajectoryPoint, ViaPoints, Waypoint,
};
use orientate_examples::arm::TwoLinkArm;
use orientate_examples::figure::{Color, Corner, Figure, save_panels};
use orientate_examples::harness::{Options, require, tracking_command};
use orientate_examples::legs::LegFollower;
use orientate_examples::metrics::{AxisLimits, LimitMetrics, TrackingMetrics};

/// The time step, in seconds.
const TIME_STEP: f64 = 0.001;
/// How close the joints must be to a waypoint to count as there, in radians.
const ACCEPTANCE_RADIUS: f64 = 0.002;

/// Joint angles or rates: shoulder, elbow.
type Joints = Vector2<f64>;
/// The via points of the tour, with room for 8.
type Tour = ViaPoints<Joints, 8>;

// --8<-- [start:limits]
/// The arm's joint ranges, speeds and accelerations.
fn joint_limits() -> Result<AxisLimits<f64, 2>, GuidanceError> {
    AxisLimits::new(
        Vector2::new(-2.5, -2.6),
        Vector2::new(2.5, 2.6),
        Vector2::new(2.0, 2.5),
        Vector2::new(6.0, 8.0),
    )
}

/// The speeds to plan with: below the arm's, so the tracker has room to correct.
const PLANNING_VELOCITY: Joints = Vector2::new(1.5, 2.0);
/// The accelerations to plan with, also below the arm's.
const PLANNING_ACCELERATION: Joints = Vector2::new(4.0, 6.0);
// --8<-- [end:limits]

/// One step of a run.
struct Sample {
    /// The time, in seconds.
    time: f64,
    /// The setpoint the law returned.
    setpoint: Setpoint<Joints>,
    /// Where the end effector was, in meters.
    end_effector: Vector2<f64>,
}

/// What one run measured.
struct Run {
    /// Every step.
    samples: Vec<Sample>,
    /// $\lVert p(q_d) - p(q) \rVert$, the error at the end effector, in meters.
    tracking: TrackingMetrics<f64>,
    /// The reference against the joint limits.
    reference_limits: LimitMetrics<f64, 2>,
    /// The arm against the joint limits.
    arm_limits: LimitMetrics<f64, 2>,
    /// Where the joints ended.
    final_joints: Joints,
}

impl Run {
    /// The samples outside a limit, of the reference and of the arm.
    const fn violations(&self) -> (u32, u32) {
        (self.reference_limits.violations(), self.arm_limits.violations())
    }

    /// The end effector's path.
    fn path(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.samples
            .iter()
            .map(|sample| (sample.end_effector.x, sample.end_effector.y))
    }

    /// When the reference last moved, in seconds.
    fn moving_until(&self) -> f64 {
        self.samples
            .iter()
            .rfind(|sample| sample.setpoint.velocity.norm() > 1e-9)
            .map_or(0.0, |sample| sample.time)
    }
}

/// Plays setpoints to a PD tracker with feedforward on the arm's joints.
fn run(
    home: Joints,
    steps: u32,
    mut law: impl FnMut(&Joints) -> Result<Setpoint<Joints>, GuidanceError>,
) -> Result<Run, GuidanceError> {
    let mut arm = TwoLinkArm::new(0.4, 0.3, home)?;
    let mut samples = Vec::new();
    let mut tracking = TrackingMetrics::new();
    let mut reference_limits = LimitMetrics::new(joint_limits()?);
    let mut arm_limits = LimitMetrics::new(joint_limits()?);
    for step in 0..steps {
        // --8<-- [start:loop]
        let setpoint = law(arm.joint_angles())?;
        let acceleration = tracking_command(&setpoint, arm.joint_angles(), arm.joint_velocities());

        let end_effector = arm.end_effector()?;
        tracking.record(&arm.forward_kinematics(&setpoint.position)?, &end_effector)?;
        reference_limits.record(&setpoint)?;
        arm_limits.record(&Setpoint::new(
            *arm.joint_angles(),
            *arm.joint_velocities(),
            acceleration,
        ))?;
        // --8<-- [end:loop]
        samples.push(Sample {
            time: f64::from(step) * TIME_STEP,
            setpoint,
            end_effector,
        });
        arm.step(&acceleration, TIME_STEP)?;
    }
    Ok(Run {
        samples,
        tracking,
        reference_limits,
        arm_limits,
        final_joints: *arm.joint_angles(),
    })
}

/// The farthest a path gets from the straight line between its ends, in meters.
fn largest_stray(run: &Run) -> f64 {
    let (Some(first), Some(last)) = (run.samples.first(), run.samples.last()) else {
        return 0.0;
    };
    let chord = last.end_effector - first.end_effector;
    run.samples
        .iter()
        .map(|sample| {
            let offset = sample.end_effector - first.end_effector;
            (offset.x * chord.y - offset.y * chord.x).abs() / chord.norm()
        })
        .fold(0.0, f64::max)
}

// --8<-- [start:retime]
/// Joins the stops with quintics that don't stop, slowed until they fit the planning limits.
///
/// Playing a trajectory $k$ times slower divides its speeds by $k$ and its accelerations by
/// $k^2$, so the smallest $k$ that fits is
///
/// ```math
/// k = \max_j \max\left( \frac{\max_t |\dot{q}_j|}{v_{\max,j}},
///     \sqrt{\frac{\max_t |\ddot{q}_j|}{a_{\max,j}}} \right)
/// ```
fn tour_without_stops(stops: &[Joints]) -> Result<Tour, GuidanceError> {
    let first_guess = via_points(stops, 1.0)?;
    let (mut speed_ratio, mut acceleration_ratio) = (0.0_f64, 0.0_f64);
    for step in 0..=10_000_u32 {
        let setpoint = first_guess.sample(first_guess.duration() * f64::from(step) / 10_000.0)?;
        speed_ratio = speed_ratio.max(setpoint.velocity.abs().component_div(&PLANNING_VELOCITY).max());
        acceleration_ratio =
            acceleration_ratio.max(setpoint.acceleration.abs().component_div(&PLANNING_ACCELERATION).max());
    }
    // The peak can fall between two samples, so leave a little room.
    via_points(stops, 1.001 * speed_ratio.max(acceleration_ratio.sqrt()))
}

/// The stops as via points, `leg_time` seconds apart, at the mean velocity of the two legs that meet
/// there.
fn via_points(stops: &[Joints], leg_time: f64) -> Result<Tour, GuidanceError> {
    let mut trajectory = Trajectory::new();
    let mut time = 0.0;
    for (index, stop) in stops.iter().enumerate() {
        let before = index.checked_sub(1).and_then(|index| stops.get(index));
        let after = stops.get(index.saturating_add(1));
        let velocity = match (before, after) {
            (Some(before), Some(after)) => (after - before) / (2.0 * leg_time),
            // At rest at both ends.
            _ => Vector2::zeros(),
        };
        trajectory.push(TrajectoryPoint::new(
            time,
            Setpoint::new(*stop, velocity, Vector2::zeros()),
        ))?;
        time += leg_time;
    }
    ViaPoints::new(trajectory, Interpolation::Quintic)
}
// --8<-- [end:retime]

/// The time courses of each joint's speed over its limit, and of its acceleration.
fn limit_panels(runs: &[(&str, Color, &Run)]) -> Result<Vec<Figure>, GuidanceError> {
    let limits = joint_limits()?;
    let end = runs
        .iter()
        .filter_map(|(_, _, run)| run.samples.last())
        .map(|sample| sample.time)
        .fold(0.0, f64::max);
    let mut speed = Figure::new("time (s)", "shoulder speed (rad/s)")
        .legend(Corner::MiddleRight)
        .dashed(
            "joint limit",
            Color::Red,
            [(0.0, limits.max_velocity().x), (end, limits.max_velocity().x)],
        );
    let mut acceleration = Figure::new("time (s)", "shoulder accel. (rad/s²)");
    for bound in [limits.max_acceleration().x, -limits.max_acceleration().x] {
        acceleration = acceleration.dashed("", Color::Red, [(0.0, bound), (end, bound)]);
    }
    for (name, color, run) in runs {
        let samples = &run.samples;
        speed = speed.line(
            name,
            *color,
            samples.iter().map(|sample| (sample.time, sample.setpoint.velocity.x)),
        );
        acceleration = acceleration.line(
            "",
            *color,
            samples
                .iter()
                .map(|sample| (sample.time, sample.setpoint.acceleration.x)),
        );
    }
    Ok(vec![speed, acceleration])
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env()?;

    // --8<-- [start:move]
    let home = Vector2::new(-0.5, 1.0);
    let target = Vector2::new(1.2, -0.8);
    let trapezoid = LinearSegment::trapezoidal(home, target, PLANNING_VELOCITY, PLANNING_ACCELERATION)?;
    let minimum_jerk = LinearSegment::minimum_jerk_with_limits(home, target, PLANNING_VELOCITY, PLANNING_ACCELERATION)?;
    // --8<-- [end:move]
    let (mut trapezoid_player, mut minimum_jerk_player) = (Sampler::new(trapezoid), Sampler::new(minimum_jerk));
    let trapezoid_run = run(home, 3000, |_| trapezoid_player.update(&(), TIME_STEP))?;
    let minimum_jerk_run = run(home, 3000, |_| minimum_jerk_player.update(&(), TIME_STEP))?;

    // --8<-- [start:tour]
    let stops = [
        Vector2::new(-0.5, 1.0),
        Vector2::new(0.3, 1.6),
        Vector2::new(1.1, 1.2),
        Vector2::new(1.6, 0.3),
    ];
    let mut mission = Mission::<Joints, 8>::new();
    for stop in stops.iter().skip(1) {
        mission.push(Waypoint::new(*stop, ACCEPTANCE_RADIUS)?)?;
    }
    let mut stopping = LegFollower::new(
        mission,
        SwitchingRule::AcceptanceRadius,
        PLANNING_VELOCITY,
        PLANNING_ACCELERATION,
    )?;
    let mut passing = Sampler::new(tour_without_stops(&stops)?);
    // --8<-- [end:tour]
    let stopping_run = run(home, 4000, |joints| stopping.update(joints, TIME_STEP))?;
    let passing_run = run(home, 4000, |_| passing.update(&(), TIME_STEP))?;

    println!(
        "{:<22}{:>10}{:>16}{:>18}{:>12}",
        "", "time (s)", "end error (mm)", "worst error (mm)", "violations"
    );
    let last_stop = Vector2::new(1.6, 0.3);
    for (name, run, goal) in [
        ("move, trapezoid", &trapezoid_run, target),
        ("move, minimum jerk", &minimum_jerk_run, target),
        ("tour, stopping", &stopping_run, last_stop),
        ("tour, via points", &passing_run, last_stop),
    ] {
        let arm = TwoLinkArm::new(0.4, 0.3, home)?;
        let final_error = (arm.forward_kinematics(&run.final_joints)? - arm.forward_kinematics(&goal)?).norm();
        let worst_error = run.tracking.max_error().unwrap_or(f64::NAN);
        println!(
            "{name:<22}{:>10.3}{:>16.4}{:>18.3}{:>12}",
            run.moving_until(),
            final_error * 1000.0,
            worst_error * 1000.0,
            run.violations().0.saturating_add(run.violations().1)
        );
        require(final_error < 1e-4, "the arm reaches the goal")?;
        require(
            run.violations() == (0, 0),
            "the reference and the arm keep to the joint limits",
        )?;
    }
    // The same stops with minimum-jerk segments, as smooth as the via points.
    let mut smooth_stopping = 0.0;
    for (from, to) in stops.iter().zip(stops.iter().skip(1)) {
        let leg = LinearSegment::minimum_jerk_with_limits(*from, *to, PLANNING_VELOCITY, PLANNING_ACCELERATION)?;
        smooth_stopping += leg.duration();
    }
    println!("stopping at each with minimum-jerk legs would take {smooth_stopping:.3} s");
    let stray = largest_stray(&trapezoid_run);
    println!("the end effector strays up to {stray:.3} m from the straight line of the move");

    if options.figure {
        let move_panels = limit_panels(&[
            ("trapezoid", Color::Blue, &trapezoid_run),
            ("minimum jerk", Color::Orange, &minimum_jerk_run),
        ])?;
        println!("wrote {}", save_panels("two_link_arm_move", &move_panels)?.display());
        let tour_panels = limit_panels(&[
            ("stopping", Color::Blue, &stopping_run),
            ("via points", Color::Orange, &passing_run),
        ])?;
        println!("wrote {}", save_panels("two_link_arm_tour", &tour_panels)?.display());
        let arm = TwoLinkArm::new(0.4, 0.3, home)?;
        let corners = stops
            .iter()
            .map(|stop| arm.forward_kinematics(stop).map(|point| (point.x, point.y)))
            .collect::<Result<Vec<_>, _>>()?;
        let plan = Figure::new("x (m)", "y (m)")
            .equal_axes()
            .legend(Corner::LowerLeft)
            .line("stopping", Color::Blue, stopping_run.path())
            .line("via points", Color::Orange, passing_run.path())
            .dots("stop", Color::Black, corners);
        println!("wrote {}", plan.save("two_link_arm_path")?.display());
    }

    require(
        stray > 0.05,
        "a straight line in joint space is curved at the end effector",
    )?;
    require(
        passing_run.moving_until() < smooth_stopping,
        "passing through is faster than stopping as smoothly",
    )?;
    Ok(())
}
