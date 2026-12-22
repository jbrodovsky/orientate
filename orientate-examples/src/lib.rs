//! Worked examples for `orientate` and the simulators that generate their data (unpublished).
//!
//! The runnable examples live in `examples/` (`cargo run -p orientate-examples --example <name>`).
//! The modules below are their simulated-data generators: plants and metrics that every guidance
//! law is verified against in closed loop. The crate needs `std` and never ships, so simulation
//! dependencies stay out of the core crate's tree.
//!
//! - [`plant`]: an $N$-axis double integrator, the baseline plant for configuration-space laws,
//!   and its rotational counterpart on $SO(3)$ for orientation laws
//! - [`arm`]: a planar 2-link arm, a joint-space plant with forward kinematics
//! - [`vehicle`]: a kinematic unicycle, a heading autopilot, and steady or gusting wind and
//!   current
//! - [`metrics`]: tracking-error, limit-violation, cross-track and time-to-waypoint metrics
//! - [`flight`]: the closed loop the path-following examples share
//! - [`figure`]: the SVG figures of the user guide
//!
//! The vehicle plant is generic on purpose: callers adapt it to their own vehicle rather than
//! pick a named model. Target motion arrives with the milestone that needs it.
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

pub mod arm;
pub mod figure;
pub mod flight;
pub mod metrics;
pub mod plant;
pub mod vehicle;

/// Re-export of the core guidance crate that the simulator drives.
pub use orientate;
