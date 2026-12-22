# Paths and cross-track error

## Theory

Path-following laws don't read the path itself, only the vehicle's place relative to it. Project the
position $p$ onto the path to get the closest point $q$, with the unit tangent $\hat t$ there. The signed
distance to the side is the **cross-track error**

$$
e = (p - q) \cdot \hat n, \qquad \hat n = (-\hat t_2,\ \hat t_1).
$$

$\hat n$ is the tangent turned a quarter turn, from the first axis toward the second. Two more quantities
complete the picture: the path's course $\chi_p$, and its curvature $\kappa$.

**Signs.** Angles are positive from the first axis toward the second. What that looks like depends on your
axes:

| Axes | A positive turn is | $e > 0$ is |
|---|---|---|
| east, north (ENU) | counterclockwise from above | left of the path |
| north, east (NED) | clockwise from above | right of the path |

On an orbit of radius $\rho$ about $c$, with $d = \lVert p - c \rVert$, the error depends on the direction of
travel: $e = \rho - d$ for a positive turn and $e = d - \rho$ for a negative one. Either way, $e > 0$
means the vehicle is on the $\hat n$ side.

**Course and heading.** The *course* $\chi$ is the direction of motion over the ground. The *heading*
$\psi$ is where the nose points. Wind and current make them differ. Every law here commands a course.

## In orientate

| Type | What it is |
|---|---|
| `Line::new(start, end)` | an infinite line through two points, with a direction |
| `Orbit::new(center, radius, turn)` | a circle, turning `Turn::Positive` or `Turn::Negative` |
| `DubinsPath::shortest(start, goal, radius)` | a shortest curvature-bounded curve between two poses ([Dubins paths](dubins.md)) |
| `PathState::new(&vehicle, &path)` | the vehicle projected onto the path: what the laws read |
| `CourseSetpoint` | what they return: a course and a course rate, for feedforward |
| `CourseRateLimiter::new(max_rate)` | a filter that limits how fast the command turns |

Implement the `Path` trait to follow a curve of your own. A `Line` doesn't end at its second point. A
[sequencer](sequencing.md) decides when to leave it.

!!! note "Planar only"
    Path following works in two dimensions ([#63](https://github.com/jbrodovsky/orientate/issues/63)).
    Give it the horizontal position, and run altitude or depth as a separate loop.

**The course-rate limit** belongs outside the law. When the path changes, the law's memory should reset, but
the command still shouldn't jump. A separate limiter remembers the last command across the switch.

## Example

```bash
cargo run -p orientate-examples --example paths
```

```rust
--8<-- "orientate-examples/examples/paths.rs:projection"
```

```rust
--8<-- "orientate-examples/examples/paths.rs:limit"
```

```text
path                 error (m) path course (deg)
line                    10.000               0.0
line, reversed         -10.000             180.0
positive orbit         -10.828              99.5
negative orbit          10.828             -80.5
fastest course change: raw 78.5 rad/s, limited 0.300 rad/s
```

![Commanded course through a right-angled corner, with and without the rate limiter](../examples/figures/paths.svg)


Reversing the line flips the sign: the vehicle hasn't moved, but it is now on the other side of the direction
of travel. At the corner the law's command jumps by $90°$ in one step. The limiter turns it into a steady turn
at 0.3 rad/s. The vehicle runs wide while it turns, so the law then asks for more than $90°$ to come back.

**Next:** [Line of sight](los.md).
