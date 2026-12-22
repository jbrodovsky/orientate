# Line of sight

## Theory

Pick a point on the path a **lookahead distance** $\Delta$ ahead of the closest point, and steer straight for it.
With the path course $\chi_p$ and [cross-track error](paths.md) $e$,

$$
\chi_d = \chi_p - \arctan\!\left(\frac{e}{\Delta}\right).
$$

Far away, $e \gg \Delta$, this heads straight at the path. Close in, it bends smoothly onto it.

**Convergence.** A vehicle that holds $\chi_d$ at ground speed $U$ closes on a line as

$$
\dot e = -\frac{U e}{\sqrt{e^2 + \Delta^2}} \;\approx\; -\frac{U}{\Delta}\, e \quad \text{near the path},
$$

an exponential with time constant $\Delta / U$. The command never turns faster than $0.385\, U / \Delta$ on the
way in.

**Choosing $\Delta$.** It is the only parameter. A short lookahead converges fast and turns hard. If $\Delta / U$
gets near the vehicle's own turning lag, the path starts to oscillate. Keep it several times longer than that lag.

**Assumptions:** the vehicle flies the *course* it is given. An autopilot that holds a heading instead gets pushed
sideways by a cross-current of speed $w$, and settles off the path by

$$
e = \frac{\Delta\, w}{\sqrt{U^2 - w^2}},
$$

with $U$ now the speed through the water. [Integral line of sight](ilos.md) removes this.

## In orientate

`LineOfSight::new(lookahead)`. It reads a `PathState` and returns a `CourseSetpoint`, with the course rate

$$
\dot\chi_d = \dot\chi_p - \frac{\Delta\, \dot e}{e^2 + \Delta^2}
$$

as feedforward. It has no memory, so there is nothing to reset.

## Example

```bash
cargo run -p orientate-examples --example line_of_sight
```

```rust
--8<-- "orientate-examples/examples/line_of_sight.rs:follow"
```

```text
 lookahead (m)   time constant (s)       predicted (s)
            10               2.001               2.000
            30               6.000               6.000
```

![Two approaches to a line, with short and long lookahead](../examples/figures/line_of_sight.svg)


Both start 40 m off, moving parallel to the line at 5 m/s. The measured time constants match $\Delta / U$. The short
lookahead gets there first by turning almost straight at the line.

**Next:** [Integral line of sight](ilos.md). **In depth:** [vehicle patrol](../examples/patrol.md).
