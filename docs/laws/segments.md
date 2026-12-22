# Straight-line segments

## Theory

The shortest move from $q_0$ to $q_f$ is a straight line in configuration space (a geodesic),
followed at the pace of a [time scaling](time-scaling.md):

$$
q(t) = q_0 \boxplus s(t) \, (q_f \boxminus q_0), \qquad
\dot{q} = \dot{s} \, (q_f \boxminus q_0), \qquad
\ddot{q} = \ddot{s} \, (q_f \boxminus q_0).
$$

All axes start and stop together. With per-axis limits, the slowest axis sets the pace:

$$
\dot{s}_{\max} = \min_j \frac{v_{\max,j}}{\lvert \delta_j \rvert}, \qquad
\ddot{s}_{\max} = \min_j \frac{a_{\max,j}}{\lvert \delta_j \rvert}, \qquad
\delta = q_f \boxminus q_0.
$$

On [orientations](../concepts/configurations.md) the same formula is a rotation about one fixed
body axis, the shortest one.

## Example: three joints

```rust
--8<-- "orientate-examples/examples/segments.rs:joints"
```

![Joint positions](../examples/figures/segment_position.svg)
![Joint velocities: axis 1 is at its limit and the others follow](../examples/figures/segment_velocity.svg)

## Example: an attitude slew

```rust
--8<-- "orientate-examples/examples/segments.rs:attitude"
```

![Euler angles during the slew](../examples/figures/slew_angles.svg)
![Body rate magnitude during the slew](../examples/figures/slew_rate.svg)

```sh
cargo run -p orientate-examples --example segments -- --figure
```
