//! Desktop guidance simulation for `orientate` (unpublished).
//!
//! The planned home of vehicle models (unicycle, fixed-wing kinematics, surface vessel),
//! missions, wind and current, target motion for intercept scenarios, and the metrics every
//! guidance law is verified against: cross-track error, miss distance, time to waypoint and
//! command effort. It needs `std` and never ships, so simulation dependencies stay out of the
//! core crate's tree.
//!
//! **Status:** placeholder. It re-exports the core so examples can depend on one crate.
//!
//! # Examples
//!
//! ```
//! use orientate_sim::orientate::GuidanceError;
//!
//! assert_eq!(GuidanceError::NonFinite.to_string(), "non-finite value encountered");
//! ```

/// Re-export of the core guidance crate that the simulator drives.
pub use orientate;
