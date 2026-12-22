# Via points

## Theory

A segment stops at each end. To pass *through* a list of points without stopping, give each a time
$t_i$, a position $q_i$ and a velocity $\dot q_i$, and join neighbors with a polynomial that matches
both ends. This is Hermite interpolation. With $h = t_{i+1} - t_i$ and $\tau = (t - t_i)/h$, on each
axis:

$$
q(\tau) = \sum_{k=0}^{n} c_k\, \tau^k
$$

| | Matches at each point | Continuous |
|---|---|---|
| **Cubic** ($n = 3$) | position, velocity | velocity; acceleration jumps |
| **Quintic** ($n = 5$) | position, velocity, acceleration | velocity and acceleration |

Use quintic when a step in commanded acceleration matters, as it does with feedforward to a torque
controller. Cubic is simpler when you don't know what the accelerations should be.

**Assumptions:** you choose the times and velocities, and they shape the motion. A velocity too large
for its interval makes the curve overshoot or double back.

!!! warning "Limits are not checked"
    `ViaPoints` returns whatever the polynomial says, even past your speed and acceleration limits
    ([#61](https://github.com/jbrodovsky/orientate/issues/61)). Sample the result and slow it down
    if needed: playing a trajectory $k$ times slower divides its speeds by $k$ and its
    accelerations by $k^2$. The [two-link arm](../examples/two-link-arm.md#passing-through) does this.

## In orientate

- `Trajectory<C, CAP>` holds the points, at most `CAP` of them, in place. Times must increase.
- `ViaPoints::new(trajectory, interpolation)` samples between them, with `Interpolation::Cubic` or
  `Interpolation::Quintic`. It works on `SVector` only.
- `ViaPoints` is a `Reference`, so a `Sampler` plays it, just like a segment.

## Example

```bash
cargo run -p orientate-examples --example via_points
```

```rust
--8<-- "orientate-examples/examples/via_points.rs:via_points"
```

```text
              peak speed     peak accel.    accel. jump at 1 s
cubic              0.833           3.000                 3.733
quintic            1.001           2.904                 0.000
```

![Position, velocity and acceleration through four via points, cubic and quintic](../examples/figures/via_points.svg)


Both curves pass through every point at the velocity asked for. The difference is in the bottom panel:
the cubic's acceleration jumps by 3.7 m/s² at 1 s, and the quintic's passes through the value given.

**Next:** [Waypoint sequencing](sequencing.md).
