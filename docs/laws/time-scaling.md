# Time scaling

## Theory

A time scaling $s(t)$ runs from 0 to 1 over a move. It separates *when* from *where*: a path
gives the geometry, and the scaling gives the schedule along it.

**Minimum jerk** is the quintic that starts and ends at rest with zero acceleration. With
$\tau = t / T$,

$$
s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5.
$$

Its peak rate is $15 / (8T)$ and its peak acceleration $10\sqrt{3} / (3T^2)$, so the shortest
duration within limits is

$$
T = \max\left( \frac{15}{8 \dot{s}_{\max}},
\sqrt{\frac{10\sqrt{3}}{3 \ddot{s}_{\max}}} \right).
$$

**Trapezoidal** accelerates at the limit, cruises at the rate limit and decelerates. It is faster,
but its acceleration jumps. If the move is too short to reach the rate limit, the profile is a
triangle.

## Example

```rust
--8<-- "orientate-examples/examples/time_scaling.rs:scalings"
```

```sh
cargo run -p orientate-examples --example time_scaling -- --figure
```

![Path parameter of both scalings](../examples/figures/time_scaling_value.svg)
![Rate of both scalings](../examples/figures/time_scaling_rate.svg)
![Acceleration of both scalings](../examples/figures/time_scaling_acceleration.svg)
