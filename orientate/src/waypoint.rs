//! Waypoints and trajectories (v0.1, planned): the contract with the companion computer.
//!
//! A `Waypoint` is a position, with optional course, speed, acceptance radius and loiter
//! behavior. A `Trajectory` is a fixed-capacity, time-parameterized sequence of position,
//! velocity and acceleration samples. The companion computer plans globally (for example with
//! the `pathfinding` crate) and uploads these; the flight controller only ever follows them.
//! They are plain data, so they serialize across a link without dragging in planner types.
//!
//! Nothing is implemented yet.
