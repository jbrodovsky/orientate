//! Vehicle guidance (planned): laws that steer a vehicle along a path or onto a target.
//!
//! Built on the configuration-space core, with $N = 2$ or $3$ positions. Vehicle laws return
//! their own setpoints (a course $\chi_d$, a lateral acceleration $a_c$) rather than
//! [`Setpoint`](crate::Setpoint). Local NED and ENU positions get distinct types here, so a
//! waypoint in one frame can't be followed in the other by accident (docs/design.md,
//! decision 10).
//!
//! - [`path`]: LOS and ILOS, pure pursuit and vector field guidance (v0.3)
//! - [`pronav`]: proportional navigation for intercept and homing (v0.4)
//!
//! Nothing is implemented yet.
//!
//! # Examples
//!
//! Line-of-sight guidance will command the course $\chi_d = \chi_p - \arctan(e / \Delta)$
//! from the path angle $\chi_p$, the cross-track error $e$ and the lookahead distance
//! $\Delta > 0$. A fallible step refuses a bad lookahead instead of dividing by zero:
//!
//! ```
//! use orientate::GuidanceError;
//!
//! fn line_of_sight_course(
//!     path_angle: f64,
//!     cross_track_error: f64,
//!     lookahead_distance: f64,
//! ) -> Result<f64, GuidanceError> {
//!     if !(lookahead_distance > 0.0) {
//!         return Err(GuidanceError::InvalidParameter);
//!     }
//!     Ok(path_angle - (cross_track_error / lookahead_distance).atan())
//! }
//!
//! // On the path, steer along it; off to the side, steer back toward it.
//! assert_eq!(line_of_sight_course(0.5, 0.0, 10.0)?, 0.5);
//! assert!(line_of_sight_course(0.0, 5.0, 10.0)? < 0.0);
//! assert_eq!(line_of_sight_course(0.0, 5.0, 0.0), Err(GuidanceError::InvalidParameter));
//! # Ok::<(), GuidanceError>(())
//! ```

pub mod path;
pub mod pronav;
