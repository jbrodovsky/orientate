//! Worked examples for `orientate` and the simulators that generate their data (unpublished).
//!
//! The runnable examples live in `examples/` (`cargo run -p orientate-examples --example <name>`).
//! The modules below are their simulated-data generators: plants and metrics that every guidance
//! law is verified against in closed loop. The crate never ships, so simulation and plotting
//! dependencies stay out of the core crate's tree. Its default `std` feature covers [`harness`],
//! [`figure`] and [`metrics`]; without it the crate is `no_std`, which is what the firmware in
//! `orientate-examples/firmware` compiles.
//!
//! - [`plant`]: an $N$-axis double integrator, the baseline plant for configuration-space laws,
//!   and its rotational counterpart on $SO(3)$ for orientation laws
//! - [`arm`]: a planar 2-link arm, a joint-space plant with forward kinematics
//! - [`vehicle`]: a kinematic unicycle, a heading autopilot, and steady or gusting wind and
//!   current
//! - [`legs`]: a mission flown as one limited segment per leg, in any configuration space
//! - [`patrol`]: a vehicle's mission guidance, shared by the desktop example and the firmware
//! - [`pose`]: a planar pose, a configuration space of the crate's own
//! - [`harness`]: closed-loop runs and command-line options shared by every example
//! - [`figure`]: the SVG figures of the user guide, written with `--figure`
//! - [`metrics`]: tracking-error, limit-violation, cross-track and time-to-waypoint metrics
//! - [`homing`]: target motion models and a point-mass interceptor with optional autopilot lag
//! - [`metrics`]: tracking-error, limit-violation, cross-track, time-to-waypoint and miss-distance
//!   metrics
//!
//! The vehicle plant is generic on purpose: callers adapt it to their own vehicle rather than
//! pick a named model.
//!
//! # Examples
//!
//! Drive a planar double integrator toward a setpoint with a PD tracker and measure the error:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{GuidanceError, Setpoint};
//! use orientate_examples::metrics::TrackingMetrics;
//! use orientate_examples::plant::DoubleIntegrator;
//!
//! let setpoint = Setpoint::hold(Vector2::new(1.0, -1.0));
//! let mut plant = DoubleIntegrator::new(Vector2::zeros())?;
//! let mut metrics = TrackingMetrics::new();
//! for _ in 0..2000 {
//!     let error = setpoint.position - plant.position();
//!     let acceleration = setpoint.acceleration + error * 4.0 - plant.velocity() * 4.0;
//!     plant.step(&acceleration, 0.01)?;
//!     metrics.record(&setpoint.position, plant.position())?;
//! }
//! assert!((setpoint.position - plant.position()).norm() < 1e-6);
//! assert!(metrics.max_error().is_some_and(|max| max <= 2.0_f64.sqrt()));
//! # Ok::<(), GuidanceError>(())
//! ```

#![cfg_attr(not(feature = "std"), no_std)]

pub mod arm;
#[cfg(feature = "std")]
pub mod figure;
#[cfg(feature = "std")]
pub mod harness;
pub mod legs;
#[cfg(feature = "std")]
pub mod homing;
pub mod metrics;
pub mod patrol;
pub mod plant;
pub mod pose;
pub mod vehicle;

/// Re-export of the core guidance crate that the simulator drives.
pub use orientate;
