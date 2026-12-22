# Time scaling

## Theory

A move has a shape and a schedule. Time scaling separates the two. The shape is a path from start
to goal, and the schedule is one number $s(t)$ that runs from 0 to 1 over the duration $T$. Any
rest-to-rest profile then serves any path in any space:

$$
q(t) = q_0 \boxplus s(t)\, \Delta, \qquad
\dot q = \dot s\, \Delta, \qquad
\ddot q = \ddot s\, \Delta, \qquad
\Delta = q_f \boxminus q_0.
$$

**Minimum jerk.** The profile that minimizes the integral of squared jerk, starting and ending with
zero velocity and acceleration, is a quintic. With $\tau = t / T$,

$$
s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5, \qquad
\dot s_{\max} = \frac{15}{8\,T}, \qquad
\ddot s_{\max} = \frac{10\sqrt{3}}{3\,T^2}.
$$

**Trapezoidal.** Accelerate at the limit $a$, cruise at the limit $v$, decelerate at $a$. This is the
fastest profile within both limits:

$$
T = \frac{1}{v} + \frac{v}{a} \quad \text{if } v^2 \le a.
$$

If $v^2 > a$ there is no room to reach $v$. The trapezoid loses its flat top and becomes a triangle
that peaks at $\sqrt{a}$, with $T = 2/\sqrt{a}$.

**Trade-off.** The trapezoid's acceleration steps at each corner. Those steps can excite a flexible
structure, and no real actuator follows them exactly. Minimum jerk has no steps but takes longer
within the same limits.

## In orientate

| Type | Construct | Parameters |
|---|---|---|
| `MinimumJerk` | `new(duration)` | the duration $T$ |
| | `with_limits(max_rate, max_acceleration)` | the shortest $T$ within limits on $\dot s$, $\ddot s$ |
| `Trapezoidal` | `new(max_rate, max_acceleration)` | limits on $\dot s$, $\ddot s$ |

Both implement `TimeScaling`, whose `sample(time)` returns $s$, $\dot s$ and $\ddot s$. You rarely
call them directly, because the [segment](segments.md) constructors build them from per-axis limits.

## Example

```bash
cargo run -p orientate-examples --example time_scaling
```

```rust
--8<-- "orientate-examples/examples/time_scaling.rs:scalings"
```

```text
scaling          T (s)   peak rate     peak accel.
minimum jerk     3.750       0.500           0.411
trapezoid        2.625       0.500           0.800
triangle         2.236       0.894           0.800
```

![Three time scalings: progress, rate and acceleration against time](../examples/figures/time_scaling.svg)


The first two share a rate limit of 0.5. The trapezoid finishes 30% sooner because it uses all of the
acceleration it is allowed, where minimum jerk uses about half. The triangle has a rate limit of 2,
which it never gets near: it peaks at $\sqrt{0.8} \approx 0.894$.

**Next:** [Straight-line segments](segments.md). **In depth:**
[two-link arm](../examples/two-link-arm.md).
