//! Closed-loop checks of the core laws on the double-integrator plants.
//!
//! A `Sampler` plays a `LinearSegment` or `ViaPoints` back to a PD tracker with feedforward, and
//! a `LinearSegment` to an attitude tracker on $SO(3)$. With exact feedforward and zero initial
//! error each plant follows its reference to integration accuracy, on any number of axes, and a
//! segment built within per-axis limits keeps its feedforward within them. A `Sequencer` walks a
//! mission on top, one segment per leg.

use nalgebra::{SVector, UnitQuaternion, Vector3};
use orientate::time_scaling::{TimeScaling, Trapezoidal};
use orientate::{
    Guidance, GuidanceError, Interpolation, LinearSegment, Mission, Progress, Reference, Sampler, Sequencer, Setpoint,
    SwitchingRule, Trajectory, TrajectoryPoint, ViaPoints, Waypoint,
};
use orientate_examples::metrics::TrackingMetrics;
use orientate_examples::plant::{AttitudeDoubleIntegrator, DoubleIntegrator};

/// A leg of a mission as the tracker follows it: the waypoint index and the segment's playback.
type Leg = (usize, Sampler<LinearSegment<SVector<f64, 6>, Trapezoidal<f64>>>);

/// The outcome of one closed-loop run.
#[derive(Debug)]
struct Run<const N: usize> {
    metrics: TrackingMetrics<f64>,
    /// The largest $|\dot{q}_{d,j}|$ the law commanded on each axis.
    peak_velocity: SVector<f64, N>,
    /// The largest $|\ddot{q}_{d,j}|$ the law commanded on each axis.
    peak_acceleration: SVector<f64, N>,
}

/// Checks the time-step half of the `Guidance` contract: a non-finite time step returns
/// `NonFinite`, a finite one that is not $> 0$ returns `InvalidParameter`, and a rejected call
/// leaves the law unchanged (compared through `Debug`).
fn assert_rejects_bad_time_steps<G: Guidance<Scalar = f64> + core::fmt::Debug>(law: &mut G, state: &G::State) {
    let before = format!("{law:?}");
    let cases = [
        (f64::NAN, GuidanceError::NonFinite),
        (f64::INFINITY, GuidanceError::NonFinite),
        (0.0, GuidanceError::InvalidParameter),
        (-0.01, GuidanceError::InvalidParameter),
    ];
    for (time_step, expected) in cases {
        assert_eq!(law.update(state, time_step).err(), Some(expected));
        assert_eq!(format!("{law:?}"), before, "a rejected update changed the law");
    }
}

/// Runs any configuration-space law against the plant with a PD tracker.
///
/// Generic over the law and over what it reads: `observe` turns the plant into the law's
/// state, so open-loop laws (`State = ()`) and laws that read the configuration share one
/// harness. Checks the time-step contract with [`assert_rejects_bad_time_steps`] first.
fn run<G, const N: usize>(
    law: &mut G,
    observe: impl Fn(&DoubleIntegrator<f64, N>) -> G::State,
    plant: &mut DoubleIntegrator<f64, N>,
    time_step: f64,
    steps: u32,
) -> Result<Run<N>, GuidanceError>
where
    G: Guidance<Scalar = f64, Setpoint = Setpoint<SVector<f64, N>>> + core::fmt::Debug,
{
    assert_rejects_bad_time_steps(law, &observe(plant));
    let (position_gain, velocity_gain) = (25.0, 10.0);
    let mut run = Run::<N> {
        metrics: TrackingMetrics::new(),
        peak_velocity: SVector::zeros(),
        peak_acceleration: SVector::zeros(),
    };
    for _ in 0..steps {
        let setpoint: Setpoint<SVector<f64, N>> = law.update(&observe(plant), time_step)?;
        if !setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        run.metrics.record(&setpoint.position, plant.position())?;
        run.peak_velocity = run
            .peak_velocity
            .zip_map(&setpoint.velocity, |peak, value| peak.max(value.abs()));
        run.peak_acceleration = run
            .peak_acceleration
            .zip_map(&setpoint.acceleration, |peak, value| peak.max(value.abs()));
        let acceleration = setpoint.acceleration
            + (setpoint.position - plant.position()) * position_gain
            + (setpoint.velocity - plant.velocity()) * velocity_gain;
        plant.step(&acceleration, time_step)?;
    }
    Ok(run)
}

#[test]
fn arm_joints_track_minimum_jerk() {
    let start = SVector::<f64, 6>::zeros();
    let goal = SVector::<f64, 6>::from([0.0, -0.5, 1.2, 0.0, 0.8, -1.0]);
    let mut law = Sampler::new(LinearSegment::minimum_jerk(start, goal, 2.0).unwrap());
    let mut plant = DoubleIntegrator::new(start).unwrap();
    let run = run(&mut law, |_| (), &mut plant, 0.001, 3000).unwrap();
    // The plant holds each acceleration for a step, lagging the feedforward by half a step:
    // the error is about jerk * time_step / (2 * position_gain) = 9 * 0.001 / 50 on joint 3.
    assert!(run.metrics.max_error().unwrap() < 5e-4, "{run:?}");
    assert!((goal - plant.position()).norm() < 1e-4);
    assert!(law.is_complete());
}

#[test]
fn planar_trapezoid_tracks_within_axis_limits() {
    let start = SVector::<f64, 2>::new(10.0, -5.0);
    let goal = SVector::<f64, 2>::new(-20.0, 40.0);
    let max_velocity = SVector::<f64, 2>::new(4.0, 5.0);
    let max_acceleration = SVector::<f64, 2>::new(1.0, 2.0);
    let segment = LinearSegment::trapezoidal(start, goal, max_velocity, max_acceleration).unwrap();
    let mut law = Sampler::new(segment);
    let mut plant = DoubleIntegrator::new(start).unwrap();
    let run = run(&mut law, |_| (), &mut plant, 0.01, 1500).unwrap();
    // The trapezoid's acceleration steps, which a PD tracker on a discrete plant follows to
    // within a few millimeters.
    assert!(run.metrics.rms_error().unwrap() < 1e-2, "{run:?}");
    assert!((goal - plant.position()).norm() < 1e-4);
    assert!(run.peak_velocity <= max_velocity * (1.0 + 1e-12), "{run:?}");
    assert!(run.peak_acceleration <= max_acceleration * (1.0 + 1e-12), "{run:?}");
    // Axis 1 moves 45 m at up to 5 m/s, the longest move, so it reaches its velocity limit.
    assert!((run.peak_velocity[1] - 5.0).abs() < 1e-9, "{run:?}");

    law.reset();
    let restart = law.update(&(), 0.01).unwrap();
    assert_eq!(restart, Setpoint::hold(start));
}

#[test]
fn saturated_plant_lags_but_stays_finite() {
    let start = SVector::<f64, 3>::zeros();
    let goal = SVector::<f64, 3>::new(5.0, 0.0, 0.0);
    let mut law = Sampler::new(LinearSegment::minimum_jerk(start, goal, 1.0).unwrap());
    let mut plant = DoubleIntegrator::builder(start).max_acceleration(2.0).build().unwrap();
    let run = run(&mut law, |_| (), &mut plant, 0.01, 1000).unwrap();
    assert!(
        run.metrics.max_error().unwrap() > 0.1,
        "saturation should cause lag: {run:?}"
    );
    assert!(plant.position().iter().all(|component| component.is_finite()));
    assert!((goal - plant.position()).norm() < 1e-2);
}

#[test]
fn arm_joints_walk_a_mission_leg_by_leg_with_holds() {
    // The sequencer reads the plant; each new leg becomes a trapezoidal segment from the leg's
    // start to its waypoint, which a sampler plays to the PD tracker. During a hold the finished
    // segment keeps commanding the waypoint. The plant can enter the radius a few steps before
    // its reference comes to rest, and the sequencer then moves on at once if the waypoint has
    // no hold. Each leg's segment starts from rest, so it waits until the previous segment has
    // finished: starting it early would step the reference velocity, and a closely tracking
    // plant can still be moving at several cm/s inside a small radius.
    let max_velocity = SVector::<f64, 6>::repeat(1.5);
    let max_acceleration = SVector::<f64, 6>::repeat(3.0);
    let radius = 1e-5;
    let waypoints = [
        Waypoint::builder(SVector::from([0.0, -0.5, 1.2, 0.0, 0.8, 0.0]), radius)
            .hold_time(0.5)
            .build()
            .unwrap(),
        Waypoint::new(SVector::from([0.6, -0.2, 0.9, 0.3, 0.4, -0.5]), radius).unwrap(),
        Waypoint::builder(SVector::from([-0.4, 0.3, 0.5, -0.2, 1.0, 0.5]), radius)
            .hold_time(0.25)
            .build()
            .unwrap(),
    ];
    let mission = Mission::<SVector<f64, 6>, 8>::from_waypoints(&waypoints).unwrap();
    let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius).unwrap();
    let home = SVector::<f64, 6>::zeros();
    assert_rejects_bad_time_steps(&mut sequencer, &home);
    let mut plant = DoubleIntegrator::new(home).unwrap();
    let (time_step, position_gain, velocity_gain) = (0.001, 25.0, 10.0);

    let mut leg: Option<Leg> = None;
    let mut planned_time = 0.0;
    let mut holding_steps = [0_u32; 3];
    let mut metrics = TrackingMetrics::new();
    let (mut peak_velocity, mut peak_acceleration) = (SVector::<f64, 6>::zeros(), SVector::<f64, 6>::zeros());
    let mut steps = 0_u32;
    let mut completed_at = None;
    loop {
        let progress = sequencer.update(plant.position(), time_step).unwrap();
        match progress {
            Progress::Moving { index, start, waypoint }
                if leg
                    .as_ref()
                    .is_none_or(|(active, sampler)| *active != index && sampler.is_complete()) =>
            {
                // Legs start in order, each from the waypoint before it.
                assert_eq!(index, leg.as_ref().map_or(0, |(active, _)| active + 1));
                let segment =
                    LinearSegment::trapezoidal(start, *waypoint.configuration(), max_velocity, max_acceleration)
                        .unwrap();
                planned_time += segment.duration();
                leg = Some((index, Sampler::new(segment)));
            }
            Progress::Holding { index, .. } => holding_steps[index] += 1,
            Progress::Complete { waypoint } => {
                assert_eq!(waypoint, waypoints[2]);
                completed_at.get_or_insert(steps);
            }
            Progress::Moving { .. } => {}
            Progress::Aborted { .. } => panic!("never aborted"),
        }
        // Two seconds past completion, the plant has settled on the last waypoint.
        if completed_at.is_some_and(|completed| steps >= completed + 2000) {
            break;
        }
        let (_, sampler) = leg.as_mut().unwrap();
        let setpoint = sampler.update(&(), time_step).unwrap();
        assert!(setpoint.is_finite());
        metrics.record(&setpoint.position, plant.position()).unwrap();
        peak_velocity = peak_velocity.zip_map(&setpoint.velocity, |peak, value| peak.max(value.abs()));
        peak_acceleration = peak_acceleration.zip_map(&setpoint.acceleration, |peak, value| peak.max(value.abs()));
        let acceleration = setpoint.acceleration
            + (setpoint.position - plant.position()) * position_gain
            + (setpoint.velocity - plant.velocity()) * velocity_gain;
        plant.step(&acceleration, time_step).unwrap();
        steps += 1;
        assert!(steps < 20_000, "the mission never completed: {progress:?}");
    }

    let elapsed = f64::from(completed_at.unwrap()) * time_step;
    let hold_time: f64 = waypoints.iter().map(Waypoint::hold_time).sum();
    let summary = format!("{metrics:?}, {elapsed} s against {planned_time} s planned, holds {holding_steps:?}");
    assert_eq!(leg.map(|(index, _)| index), Some(2), "{summary}");
    // A hold counts time, not position: the plant can touch the radius on a small overshoot
    // and still be settling when the mission completes, so check where it ends up.
    assert!(
        (waypoints[2].configuration() - plant.position()).norm() < 1e-6,
        "{summary}"
    );
    // Each hold lasts its hold time, to within a step.
    for (waypoint, held) in waypoints.iter().zip(holding_steps) {
        assert!(
            (f64::from(held) * time_step - waypoint.hold_time()).abs() <= time_step,
            "{summary}"
        );
    }
    // The mission takes the planned motion and the holds, give or take a few steps per waypoint:
    // a closely tracking plant enters each radius just before its reference comes to rest, or
    // just after.
    let settling = elapsed - (planned_time + hold_time);
    assert!(settling.abs() < 0.05, "{summary}");
    // The trapezoid's acceleration steps, followed a step late by the plant, set the error.
    assert!(metrics.max_error().unwrap() < 1e-3, "{summary}");
    assert!(peak_velocity <= max_velocity * (1.0 + 1e-12), "{summary}");
    assert!(peak_acceleration <= max_acceleration * (1.0 + 1e-12), "{summary}");
}

/// Plays a rotation back to an attitude PD tracker with feedforward and returns the tracking
/// metrics (on the attitude error angle) and the largest $|\omega_{d,j}|$ commanded per axis.
///
/// With $q_e = q^{-1} \otimes q_d$ the rotation from the body to the reference, the tracker
/// carries the reference rates into the body frame and commands
///
/// ```math
/// u = q_e \, \dot{\omega}_d + k_p \operatorname{Log}(q_e) + k_d \left( q_e \, \omega_d - \omega \right)
/// ```
fn track_attitude<S: TimeScaling<Scalar = f64> + core::fmt::Debug>(
    segment: LinearSegment<UnitQuaternion<f64>, S>,
    plant: &mut AttitudeDoubleIntegrator<f64>,
    time_step: f64,
    steps: u32,
) -> Result<(TrackingMetrics<f64>, Vector3<f64>), GuidanceError> {
    let mut law = Sampler::new(segment);
    assert_rejects_bad_time_steps(&mut law, &());
    let (attitude_gain, rate_gain) = (25.0, 10.0);
    let mut metrics = TrackingMetrics::new();
    let mut peak_rate = Vector3::zeros();
    for _ in 0..steps {
        let setpoint: Setpoint<UnitQuaternion<f64>> = law.update(&(), time_step)?;
        if !setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        peak_rate = peak_rate.sup(&setpoint.velocity.abs());
        let error = plant.orientation().inverse() * setpoint.position;
        let attitude_error = error.scaled_axis();
        metrics.record(&attitude_error, &Vector3::zeros())?;
        let rate_error = error * setpoint.velocity - plant.angular_velocity();
        let command = error * setpoint.acceleration + attitude_error * attitude_gain + rate_error * rate_gain;
        plant.step(&command, time_step)?;
    }
    if !law.is_complete() {
        return Err(GuidanceError::InvalidParameter);
    }
    Ok((metrics, peak_rate))
}

#[test]
fn attitude_tracks_slerp_within_body_rate_limits() {
    let start = UnitQuaternion::from_euler_angles(0.2, -0.1, 0.5);
    let goal = UnitQuaternion::from_euler_angles(-1.0, 0.6, 2.5);
    let (max_rate, max_angular_acceleration) = (Vector3::new(1.0, 1.0, 0.5), Vector3::repeat(2.0));

    let trapezoidal = LinearSegment::trapezoidal(start, goal, max_rate, max_angular_acceleration).unwrap();
    let mut plant = AttitudeDoubleIntegrator::new(start).unwrap();
    let (metrics, peak_rate) = track_attitude(trapezoidal, &mut plant, 0.001, 8000).unwrap();
    // As in configuration space, the error is the plant's zero-order hold on the feedforward.
    assert!(metrics.max_error().unwrap() < 5e-4, "{metrics:?}");
    assert!(plant.orientation().angle_to(&goal) < 1e-6);
    assert!((peak_rate.component_div(&max_rate)).max() <= 1.0 + 1e-12, "{peak_rate}");

    let minimum_jerk = LinearSegment::minimum_jerk(start, goal, 3.0).unwrap();
    let mut plant = AttitudeDoubleIntegrator::new(start).unwrap();
    let (metrics, _) = track_attitude(minimum_jerk, &mut plant, 0.001, 5000).unwrap();
    assert!(metrics.max_error().unwrap() < 5e-4, "{metrics:?}");
    assert!(plant.orientation().angle_to(&goal) < 1e-6);
}

#[test]
fn arm_joints_track_via_points_through_motion() {
    // Four joint-space via points, the middle two passed through in motion.
    let point = |time: f64, position: [f64; 3], velocity: [f64; 3]| {
        TrajectoryPoint::new(
            time,
            Setpoint::new(SVector::from(position), SVector::from(velocity), SVector::zeros()),
        )
    };
    let points = [
        point(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        point(1.0, [0.5, -0.3, 0.8], [0.6, -0.2, 0.4]),
        point(2.5, [1.2, 0.1, 1.0], [0.3, 0.4, -0.1]),
        point(3.5, [1.0, 0.5, 0.9], [0.0, 0.0, 0.0]),
    ];
    let trajectory = Trajectory::<SVector<f64, 3>, 16>::from_points(&points).unwrap();
    for interpolation in [Interpolation::Quintic, Interpolation::Cubic] {
        let mut law = Sampler::new(ViaPoints::new(trajectory, interpolation).unwrap());
        let mut plant = DoubleIntegrator::new(SVector::zeros()).unwrap();
        let run = run(&mut law, |_| (), &mut plant, 0.001, 5000).unwrap();
        // As for minimum jerk, the error is the plant's zero-order hold on the feedforward.
        assert!(run.metrics.max_error().unwrap() < 5e-4, "{interpolation:?}: {run:?}");
        assert!((SVector::<f64, 3>::from([1.0, 0.5, 0.9]) - plant.position()).norm() < 1e-4);
        assert!(law.is_complete());
    }
}
