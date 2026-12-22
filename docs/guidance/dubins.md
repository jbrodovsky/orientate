# Dubins paths

## Theory

A vehicle with a minimum turn radius $\rho$ cannot turn a sharp corner between two straight legs.
Given a start pose $(p_0, \chi_0)$ and a goal pose $(p_f, \chi_f)$ in the plane, the shortest
forward-only curve that satisfies the curvature bound

$$
|\kappa(s)| \le \frac{1}{\rho}
$$

is always one of six sequences of at most three segments — circular arcs of radius $\rho$ and
straight lines (Dubins, 1957; Shkel and Lumelsky, 2001): four **CSC** words (arc, straight, arc)
and two **CCC** words (three arcs, which can win when start and goal are closer than $4\rho$).

Because `orientate` carries no NED or ENU frame tag, words use the frame-neutral `Turn` convention:
`P` for `Turn::Positive`, `N` for `Turn::Negative`, and `S` for straight.

| `DubinsWord` | Short | ENU (CCW positive) | NED (CW positive) |
|---|---|---|---|
| `PositiveStraightPositive` | `PSP` | `LSL` | `RSR` |
| `NegativeStraightNegative` | `NSN` | `RSR` | `LSL` |
| `PositiveStraightNegative` | `PSN` | `LSR` | `RSL` |
| `NegativeStraightPositive` | `NSP` | `RSL` | `LSR` |
| `NegativePositiveNegative` | `NPN` | `RLR` | `LRL` |
| `PositiveNegativePositive` | `PNP` | `LRL` | `RLR` |

**Following a Dubins path.** Project a position onto each of the three bounded segments and keep
the closest point (ties break to the later segment, so the vehicle advances smoothly past
transitions). Because `DubinsPath` implements [`Path`](paths.md), every path-following law
([LOS](los.md), [ILOS](ilos.md), [pure pursuit](pure-pursuit.md), [vector field](vector-field.md))
follows it without special cases.

**Choosing $\rho$.** Plan with a turn radius slightly larger than the vehicle's physical minimum
$U / r_{\max}$, leaving turn-rate margin for cross-track correction and wind.

## In orientate

- `Pose2::new(position, course)`: a planar position and course angle.
- `DubinsPath::shortest(start, goal, min_turn_radius)`: evaluates all six words and returns the
  shortest feasible path.
- `DubinsPath::with_word(start, goal, min_turn_radius, word)`: builds one specific `DubinsWord` if
  feasible.
- `path.length()`, `path.segment_lengths()`, `path.segments()`, `path.word()`, and
  `path.sample(arc_length)` returning `(Pose2, curvature)`.

## Example

```bash
cargo run -p orientate-examples --example dubins
```

```rust
--8<-- "orientate-examples/examples/dubins.rs:plan"
```

```rust
--8<-- "orientate-examples/examples/dubins.rs:follow"
```

```text
case      word                          length (m)              segments (m)
standard  PositiveStraightPositive          143.03    5.18,   84.13,   53.72
tight     NegativePositiveNegative          180.70   32.83,  129.62,   18.25
arrival: 0.98 m off goal, heading error 2.25 deg, peak |kappa| = 0.0400 1/m
```

![Planned Dubins path and unicycle track following it with line of sight](../examples/figures/dubins.svg)

![Piecewise-constant curvature along arc length staying within the 1/rho bound](../examples/figures/dubins_curvature.svg)

The standard case takes a `PSP` (arc–straight–arc) path of 143.03 m, while the close reversal takes
a three-arc `NPN` word. Curvature is piecewise constant at $\pm 1/\rho = \pm 0.04\ \text{m}^{-1}$
and $0$, and a unicycle with a 20 m minimum turn radius follows the 25 m path to within 1 m and
$2.3°$ of the goal pose.

**Next:** [Formation guidance](formation.md).
