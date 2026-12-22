# Vector field

## Theory

Assign a course to every point of the plane, so that following the arrows from anywhere leads onto the path. Far
away, cross toward the path at a fixed **approach angle** $\chi_\infty$. Near it, bend smoothly onto the path's own
course:

$$
\chi_d = \chi_p - \chi_\infty\, \frac{2}{\pi} \arctan(k e).
$$

The gain $k$ sets how close the bend begins: at $|e| = 1/k$ the field has turned halfway (Nelson, Barber, McLain and
Beard, 2007).

**Lines and orbits** use the same formula, with $e$ and $\chi_p$ from the [path](paths.md). On an orbit the field spirals
in from outside and out from inside.

**Compared with LOS.** With $\chi_\infty = 90°$ the two are the same law, with $\Delta = 1/k$. A smaller
approach angle is the reason to choose a vector field: the vehicle keeps making progress along the path while it closes.

**Assumptions:** as for [LOS](los.md), the vehicle flies the course it is given. A steady wind leaves an offset if the
autopilot holds a heading.

## In orientate

`VectorField::new(approach_angle, gain)`, with the angle in $(0, \pi/2]$ radians and the gain in 1/m. It has no memory.

## Example

```bash
cargo run -p orientate-examples --example vector_field
```

```rust
--8<-- "orientate-examples/examples/vector_field.rs:follow"
```

```text
steepest course 50 m off the line: 52.5 deg (approach angle 60.0 deg)
start 0: 0.0000 m off the line after 60 s
start 1: 0.0000 m off the line after 60 s
start 2: -0.0000 m off the line after 60 s
```

![The course field around a line, with three vehicles following it](../examples/figures/vector_field.svg)


The arrows are the law itself, evaluated on a grid. The three vehicles can't turn instantly, so each takes a moment to line
up with the field, and then follows it in. The middle one starts out flying away from the line.

**Next:** [Loiter](loiter.md).
