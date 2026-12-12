//! Waypoint sequencing (v0.2, planned): a fixed-capacity sequence of waypoints and its state.
//!
//! The active leg runs from waypoint $q_{i-1}$ to $q_i$ in configuration space. The sequencer
//! advances when the configuration enters the acceptance radius, $\lVert q - q_i \rVert \le R$,
//! or passes the hyperplane through $q_i$ normal to the leg,
//! $(q - q_i) \cdot (q_i - q_{i-1}) \ge 0$, then holds for the waypoint's hold time. Its state
//! (active, holding, complete) is explicit and fixed-size.
//!
//! Nothing is implemented yet.
