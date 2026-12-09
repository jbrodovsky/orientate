//! Waypoint sequencing (v0.1, planned): acceptance radius, loiter and mission state.
//!
//! The active leg runs from waypoint $p_{i-1}$ to $p_i$. The mission advances when the vehicle
//! enters the acceptance radius, $\lVert p - p_i \rVert \le R$, or passes the plane through
//! $p_i$ normal to the leg. Loiter holds an orbit or position for a time or a number of turns.
//! The mission state (active, loitering, complete, aborted) is explicit and fixed-size.
//!
//! Nothing is implemented yet.
