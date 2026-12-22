# Via points

## Theory

A via-point trajectory passes through timed points $(t_i, q_i, \dot{q}_i, \ddot{q}_i)$ without
stopping. Each interval is a polynomial in $\tau = (t - t_i) / (t_{i+1} - t_i)$, fitted to its two
ends.

- **Cubic** matches position and velocity. Acceleration can jump at each point.
- **Quintic** also matches acceleration, so it is continuous.

The velocity at each point is yours to choose. `ViaPoints` interpolates vectors only, not
orientations.

## Example

```rust
--8<-- "orientate-examples/examples/via_points.rs:via"
```

```sh
cargo run -p orientate-examples --example via_points -- --figure
```

![Position through the via points](../examples/figures/via_position.svg)
![Velocity](../examples/figures/via_velocity.svg)
![Acceleration: the cubic jumps at each via point and the quintic does not](../examples/figures/via_acceleration.svg)
