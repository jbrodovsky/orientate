# Integral line of sight

## Theory

In a cross-current, a vehicle that holds a heading has to point upstream to go straight. [Line of sight](los.md)
only commands that crab angle by sitting off the path. ILOS learns it instead, by adding an integral $e_i$ of the
cross-track error with gain $\sigma$:

$$
\chi_d = \chi_p - \arctan\!\left(\frac{e + \sigma e_i}{\Delta}\right), \qquad
\dot e_i = \frac{\Delta\, e}{(e + \sigma e_i)^2 + \Delta^2}.
$$

The integral moves only while $e \ne 0$, so it comes to rest where the vehicle is on the path and
$\sigma e_i$ alone supplies the crab angle.

**Windup.** An ordinary integral grows without limit while the vehicle is far away, then overshoots. Here the
denominator grows with the error, so a distant vehicle barely integrates (Børhaug, Pavlov and Pettersen, 2008).

**Choosing $\sigma$.** A larger gain learns faster and overshoots more. Start small, and compare with the time
constant $\Delta / U$.

**Assumptions:** the drift is steady, or changes slowly compared with the learning. A gust that comes and goes
faster than that is followed late. If the autopilot already holds the ground course, there is nothing to learn, and
plain LOS does better: the [patrol](../examples/patrol.md#results) shows this.

## In orientate

`IntegralLineOfSight::new(lookahead, integral_gain)`.

!!! warning "Reset it when the path changes"
    The integral belongs to one path. Turn a corner and the current comes from a new side, so the old value pushes
    the wrong way. Call `reset()` on every switch.

## Example

```bash
cargo run -p orientate-examples --example integral_line_of_sight
```

```rust
--8<-- "orientate-examples/examples/integral_line_of_sight.rs:follow"
```

```text
LOS settles 6.290 m off the line (predicted 6.290 m)
ILOS settles 0.0001 m off the line
ILOS heading: -17.5 deg, crabbing into the current
```

![Cross-track error and heading under LOS and ILOS in a steady current](../examples/figures/integral_line_of_sight.svg)


The current is 1.5 m/s across the line, and the vehicle makes 5 m/s through the water. LOS settles at
$\Delta w / \sqrt{U^2 - w^2} = 6.29$ m, as predicted. ILOS is pushed almost as far, then learns its way back.
Both end up at the same heading, $-17.5°$. Only ILOS gets there while on the line.

**Next:** [Pure pursuit](pure-pursuit.md).
