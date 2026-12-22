# Pure pursuit

## Theory

Choose a goal point $g$ on the path at a lookahead distance $L$ from the *vehicle*, and drive the circular arc
that leaves along the current direction of motion and passes through $g$. If $\eta$ is the angle from the
velocity to the goal, that arc is a turn at rate

$$
\dot\chi_d = \frac{2\, U \sin\eta}{\min(\lVert g - p \rVert,\ L)}.
$$

It is the classic steering law for car-like robots (Coulter, 1992). In aviation the same geometry is the $L_1$ law,
where it is written as a lateral acceleration $a = U \dot\chi_d$.

Because it commands an arc, pure pursuit tracks curved paths well: on a circle, the arc to the goal point *is* the
circle.

**Choosing $L$.** Longer is smoother and slower to converge. It also has to exceed the offsets you expect, since
from further than $L$ away the goal is just the closest point.

**Assumptions:** the law commands a *turn rate about the course the vehicle has now*, $\chi_d = \chi$. An
autopilot that holds the ground course sees no error and flies the rate as intended.

!!! danger "Don't pair it with a heading autopilot in wind"
    In wind the ground course and the heading differ by the crab angle. A heading autopilot reads that difference
    as an error it can never remove, and keeps turning. In the [patrol](../examples/patrol.md#results) the vehicle
    never completes the mission. Use the course rate alone, or an autopilot that holds the ground course.

## In orientate

`PurePursuit::new(lookahead)`. `goal_point(&state)` returns $g$, which is handy for display. If the goal is behind the
vehicle, $|\eta|$ is clamped to $90°$, so the vehicle turns back at the full rate. The law has no memory.

## Example

```bash
cargo run -p orientate-examples --example pure_pursuit
```

```rust
--8<-- "orientate-examples/examples/pure_pursuit.rs:follow"
```

```text
first goal point: (-37.4, -33.2) m
 lookahead (m)  on path by (s)  peak turn rate (rad/s) final error (m)
            20            24.6                   0.332         -0.0000
            50            55.4                   0.133          0.0471
```

![Plan view of two vehicles joining a circular orbit](../examples/figures/pure_pursuit.svg)


The short lookahead heads for the nearest part of the circle and turns onto it sharply. The long one aims further round, cuts
inside and settles in its own time, with less than half the peak turn rate.

**Next:** [Vector field](vector-field.md).
