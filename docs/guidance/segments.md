# Straight-line segments

## Theory

A segment moves from $q_0$ to $q_f$ along the straight line between them, on a
[time scaling](time-scaling.md) $s(t)$:

$$
q(t) = q_0 \boxplus s(t)\, \Delta, \qquad \Delta = q_f \boxminus q_0.
$$

**Per-axis limits.** Each axis $j$ has its own limits $v_{\max,j}$ and $a_{\max,j}$. Since
$\dot q_j = \dot s\, \Delta_j$, they become limits on the one scalar $s$, and the tightest axis
decides:

$$
\dot s \le \min_j \frac{v_{\max,j}}{|\Delta_j|}, \qquad
\ddot s \le \min_j \frac{a_{\max,j}}{|\Delta_j|}.
$$

All axes therefore start together, finish together, and keep a constant ratio of speeds. This is
called phase synchronization. The slowest axis runs at its limit and the others below theirs.

**Assumptions:** the move starts and ends at rest. A segment can't begin with the system moving; for
that, see [via points](via-points.md). The line is straight in the space you give it. A straight
line in joint space is generally a curve at an arm's hand.

## In orientate

| Constructor of `LinearSegment` | Duration |
|---|---|
| `trapezoidal(start, goal, max_velocity, max_acceleration)` | the shortest within the limits |
| `minimum_jerk_with_limits(start, goal, max_velocity, max_acceleration)` | the shortest minimum-jerk one |
| `minimum_jerk(start, goal, duration)` | yours; limits are not checked |

A segment is a `Reference`: `sample(time)` gives the `Setpoint` at any time, and `duration()` how
long it takes. `Sampler::new(segment)` turns it into a guidance law that advances its own clock. Past
the end, the sampler holds the goal at rest.

!!! warning "A move of zero length"
    The two limited constructors return `InvalidParameter` when start and goal are equal, because
    nothing sets the duration. If your system may already be there, check first
    ([#62](https://github.com/jbrodovsky/orientate/issues/62)).

## Example

```bash
cargo run -p orientate-examples --example segments
```

```rust
--8<-- "orientate-examples/examples/segments.rs:segment"
```

```text
duration: 2.500 s
axis    peak speed       limit     peak accel.       limit
0            1.000       1.000           2.000       2.000
1            0.500       0.800           1.000       1.500
2            0.150       0.500           0.300       1.000
largest tracking error: 0.17 mm
```

![Position, velocity, and speed over its limit for three axes](../examples/figures/segments.svg)


Axis 0 has the most to do, so it alone reaches its limit. The other two follow the same trapezoid,
scaled down.

**Next:** [Orientation segments](orientation.md). **In depth:**
[two-link arm](../examples/two-link-arm.md), [your own space](../examples/planar-pose.md).
