//! Guidance in Rust, written the way the math is written.
//!
//! Guidance turns a plan into setpoints: given where a system is and where it should go, it
//! computes the reference the controller tracks next. The core works in any [`Configuration`]
//! space: an $N$-dimensional vector, `nalgebra::SVector<T, N>`, whatever its axes mean
//! (positions, joint angles), an orientation, `nalgebra::UnitQuaternion<T>`, or a space of
//! your own. It is `no_std`, never allocates and never
//! panics, so the same code runs in a simulation and on a microcontroller.
//!
//! **Status:** 0.x, so a minor version may break the API (see the changelog). In place:
//! configuration-space laws, a [`Sampler`] playing back a [`LinearSegment`] or [`ViaPoints`] and
//! a [`Sequencer`] walking a [`Mission`], and vehicle path following in [`vehicle::path`].
//! Homing in [`vehicle::pronav`] is a placeholder until v0.4.
//!
//! - [`configuration`]: the [`Configuration`] trait, with difference $q \boxminus q_0$ and
//!   retraction $q_0 \boxplus \delta$
//! - [`guidance`]: the [`Guidance`] trait and the [`Setpoint`]
//! - [`waypoint`]: [`Waypoint`], a configuration to reach
//! - [`trajectory`]: [`Trajectory`], a fixed-capacity, time-parameterized sequence of setpoints,
//!   and [`ViaPoints`], which samples one between its points
//! - [`time_scaling`]: rest-to-rest time scalings $s(t)$ (minimum jerk, trapezoidal)
//! - [`segment`]: [`LinearSegment`], a straight-line (geodesic) move along a time scaling, with
//!   per-axis limits, for vectors and orientations alike
//! - [`reference`](mod@reference): the [`Reference`] trait, a setpoint as a function of time, and [`Sampler`],
//!   the guidance law that plays one back
//! - [`mission`]: [`Mission`], a fixed-capacity list of waypoints, and [`Sequencer`], the law
//!   that walks it leg by leg
//! - [`vehicle`]: vehicle path following and loiter, and homing (v0.4, planned)
//! - [`error`]: [`GuidanceError`], returned by every fallible call
//!
//! The scalar, [`Configuration::Scalar`], is any `RealField + Copy`, so `f32` and `f64` share
//! one implementation.
//! [`nalgebra`] is re-exported for convenience.
//!
//! # Features
//!
//! - `std` (default): the platform's float math. Without it the crate is `no_std` and uses
//!   `libm`.
//! - `serde`: `Serialize` and `Deserialize` for [`Waypoint`], [`Trajectory`],
//!   [`TrajectoryPoint`], [`Setpoint`], [`Mission`] and [`SwitchingRule`], with or without
//!   `std`. A waypoint, trajectory or mission is checked as it is read, exactly as its
//!   constructor checks it, and a quaternion that is not unit length is refused, so data off a
//!   link can't break an invariant. An unknown field is an error, so a misspelled optional field
//!   can't silently take its default. With `serde_json`, turn on its `float_roundtrip` feature to
//!   read floats back bit for bit.
//!
//! # Examples
//!
//! A two-sample trajectory for a 6-axis arm, then the configuration-space checks every law
//! relies on:
//!
//! ```
//! use nalgebra::Vector6;
//! use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint, Waypoint};
//!
//! let home = Vector6::zeros();
//! let target = Vector6::new(0.0, -0.5, 1.2, 0.0, 0.8, 0.0);
//!
//! let mut trajectory = Trajectory::<Vector6<f64>, 64>::new();
//! trajectory.push(TrajectoryPoint::new(0.0, Setpoint::hold(home)))?;
//! trajectory.push(TrajectoryPoint::new(2.0, Setpoint::hold(target)))?;
//! assert_eq!(trajectory.duration(), Some(2.0));
//!
//! let goal = Waypoint::new(target, 0.01)?;
//! assert!(goal.is_reached(&target)?);
//! assert!(!goal.is_reached(&home)?);
//! # Ok::<(), GuidanceError>(())
//! ```
//!
//! With the `serde` feature, a waypoint uploaded as JSON is checked as it is read:
//!
//! ```
//! # #[cfg(feature = "serde")] {
//! use nalgebra::Vector3;
//! use orientate::Waypoint;
//!
//! let uploaded = r#"{"configuration": [100.0, 50.0, -20.0], "acceptance_radius": 2.0}"#;
//! let waypoint: Waypoint<Vector3<f64>> = serde_json::from_str(uploaded)?;
//! assert_eq!(waypoint.acceptance_radius(), 2.0);
//!
//! let bad_radius = r#"{"configuration": [100.0, 50.0, -20.0], "acceptance_radius": -2.0}"#;
//! assert!(serde_json::from_str::<Waypoint<Vector3<f64>>>(bad_radius).is_err());
//!
//! let misspelled = r#"{"configuration": [100.0, 50.0, -20.0], "acceptance_radius": 2.0,
//!     "hold_tme": 30.0}"#;
//! assert!(serde_json::from_str::<Waypoint<Vector3<f64>>>(misspelled).is_err());
//! # }
//! # Ok::<(), serde_json::Error>(())
//! ```
// Tests link `std` so they can assert on `to_string()` and friends in every feature
// combination. The library itself stays `no_std`: the non-test lib target and the bare-metal
// CI build check that.
#![cfg_attr(not(any(feature = "std", test)), no_std)]

pub mod configuration;
pub mod error;
pub mod guidance;
pub mod mission;
pub mod reference;
pub mod segment;
pub mod time_scaling;
pub mod trajectory;
pub mod vehicle;
pub mod waypoint;

mod storage;
mod validate;

/// Re-export of the configuration trait.
pub use configuration::Configuration;
/// Re-export of the error type returned throughout this crate.
pub use error::GuidanceError;
/// Re-export of the guidance trait and the setpoints.
pub use guidance::{Guidance, Setpoint};
/// Re-export of the mission, its sequencer, the sequencer's progress and its switching rule.
pub use mission::{Mission, Progress, Sequencer, SwitchingRule};
/// Re-export of the time-indexed reference trait and the law that samples it.
pub use reference::{Reference, Sampler};
/// Re-export of the straight-line segment.
pub use segment::LinearSegment;
/// Re-export of the trajectory container, its samples, and its via-point sampling.
pub use trajectory::{Interpolation, Trajectory, TrajectoryPoint, ViaPoints};
/// Re-export of the waypoint and its builder.
pub use waypoint::{Waypoint, WaypointBuilder};

/// Re-export of the math backend, which appears in this crate's public API.
///
/// Outside this crate, depend on `nalgebra` directly (see AGENTS.md).
pub use nalgebra;
