# orientate

Embedded GNC guidance and path following in Rust, written the way the math is written.

Guidance turns a mission into setpoints. Given the vehicle state from
[`estimate`](https://github.com/jbrodovsky/estimate), `orientate` computes the course,
acceleration or position command that [`regulate`](https://github.com/jbrodovsky/regulate)
tracks. The core is `no_std`, never allocates and never panics.

!!! warning "Status: placeholder"
    Not yet published. The workspace, CI and design philosophy are in place; no guidance law is
    implemented yet.

## An example law

Line-of-sight path following commands a course from the path angle $\chi_p$, the cross-track
error $e$ and a lookahead distance $\Delta$:

$$
\chi_d = \chi_p - \arctan\left( \frac{e}{\Delta} \right)
$$

## Roadmap for v0.1

| Building block | Scope |
|---|---|
| Waypoint and Trajectory | Shared plain-data types: the contract with the companion computer |
| Waypoint sequencing | Acceptance radius, loiter, mission state |
| Path following | LOS / ILOS with current and wind compensation, pure pursuit, vector field |
| Proportional navigation | Intercept and homing |
| Trajectory generation | Minimum jerk, trapezoidal |

Global graph planning stays on the companion computer, with the `pathfinding` crate.
