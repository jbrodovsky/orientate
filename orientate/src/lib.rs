//! Embedded GNC guidance in Rust, written the way the math is written.
//!
//! Guidance turns a mission into setpoints: given where the vehicle is (from `estimate`) and
//! where it should go, it computes the heading, course, acceleration or position command that
//! the controllers in `regulate` then track. The core is `no_std`, never allocates and never
//! panics, so the same guidance code runs in a simulation and on a flight controller.
//!
//! **Status:** placeholder. The crate builds and documents its plan; guidance laws arrive as laid
//! out in the README roadmap.
//!
//! Planned modules for v0.1:
//!
//! - [`waypoint`]: the shared `Waypoint` and `Trajectory` types, the contract with the companion
//!   computer
//! - [`mission`]: waypoint sequencing (acceptance radius, loiter, mission state)
//! - [`path`]: path following (LOS and ILOS with current and wind compensation, pure pursuit,
//!   vector field)
//! - [`pronav`]: proportional navigation for intercept and homing
//! - [`trajectory`]: trajectory generation (minimum jerk, trapezoidal velocity)
//!
//! [`error`] sits outside the list: every guidance law may return a [`GuidanceError`].
//!
//! # Examples
//!
//! Line-of-sight guidance commands the course $\chi_d = \chi_p - \arctan(e / \Delta)$ from the
//! path angle $\chi_p$, the cross-track error $e$ and the lookahead distance $\Delta > 0$. A
//! fallible step refuses a bad lookahead instead of dividing by zero:
//!
//! ```
//! use orientate::GuidanceError;
//!
//! /// chi_d = chi_p - atan(e / Δ)
//! fn line_of_sight_course(path_angle: f64, cross_track_error: f64, lookahead: f64) -> Result<f64, GuidanceError> {
//!     if !(lookahead > 0.0) {
//!         return Err(GuidanceError::InvalidParameter);
//!     }
//!     Ok(path_angle - (cross_track_error / lookahead).atan())
//! }
//!
//! // On the path, steer along it; off to the side, steer back toward it.
//! assert_eq!(line_of_sight_course(0.5, 0.0, 10.0)?, 0.5);
//! assert!(line_of_sight_course(0.0, 5.0, 10.0)? < 0.0);
//! assert_eq!(line_of_sight_course(0.0, 5.0, 0.0), Err(GuidanceError::InvalidParameter));
//! # Ok::<(), GuidanceError>(())
//! ```
// Tests link `std` so they can assert on `to_string()` and friends in every feature
// combination. The library itself stays `no_std`: the non-test lib target and the bare-metal
// CI build check that.
#![cfg_attr(not(any(feature = "std", test)), no_std)]

pub mod error;
pub mod mission;
pub mod path;
pub mod pronav;
pub mod trajectory;
pub mod waypoint;

/// Re-export of the error type returned throughout this crate.
pub use error::GuidanceError;
