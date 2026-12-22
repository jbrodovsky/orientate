# Paths and vehicle state

Path following steers a moving vehicle onto a curve in a plane. Unlike a trajectory, a path has
no clock: what matters is how far the vehicle is to the side of it, not where it "should" be.

A `Path` projects the position $p$ to the closest point $q$, with the unit tangent $\hat{t}$ and
curvature $\kappa$ there. `Line` and `Orbit` are provided. A `PathState` adds the vehicle's ground
velocity $v$ and the signed cross-track error

$$
e = (p - q) \cdot \hat{n}, \qquad \hat{n} = (-t_2, t_1).
$$

Angles are measured from the first axis toward the second. In a north-east plane that is a
compass course; in an east-north plane it is the mathematical angle. The math is the same.

## The closed loop in the examples

The path-following examples drive a unicycle (constant speed, limited turn rate) with a
proportional autopilot:

```rust
--8<-- "orientate-examples/src/flight.rs:loop"
```
