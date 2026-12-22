# Example harness

What the examples share, and how to write one.

## Running

```bash
cargo run -p orientate-examples --example segments              # print the results
cargo run -p orientate-examples --example segments -- --figure  # also redraw its figures
```

Figures go to `docs/examples/figures/`. `just figures` redraws them all. The simulations use no random numbers.

## What it provides

| Module | Holds |
|---|---|
| `harness` | the closed loops `track`, `track_attitude` and `follow`, the command line, and `require` |
| `figure` | line plots and plan views, written as SVG |
| `metrics` | tracking error, limit violations, cross-track error, time to waypoint, miss distance |
| `plant`, `arm`, `vehicle`, `homing` | things to move: double integrators, a two-link arm, a unicycle with wind, homing targets and interceptor |
| `legs`, `patrol`, `pose` | guidance built from orientate's parts, used by the longer examples |

Without the default `std` feature the crate is `no_std` and leaves out the first three. The
[firmware](firmware.md) builds it that way.

**The controllers are simple on purpose.** For a trajectory it is a PD tracker with the setpoint's acceleration as
feedforward:

$$
\ddot q = \ddot q_d + k_v (\dot q_d - \dot q) + k_p (q_d \boxminus q), \qquad k_p = 25, \quad k_v = 10.
$$

For a vehicle it is a heading loop with the course rate as feedforward, $r = \dot\chi_d + k(\chi_d - \psi)$. A real system
would use a proper controller, such as one from [regulate](https://jbrodovsky.github.io/regulate/).

## Writing an example

The shortest complete one is `segments.rs`:

```rust
--8<-- "orientate-examples/examples/segments.rs"
```

The pattern:

1. **Say what it shows** in the `//!` header, with the command to run it and what makes it fail.
2. **Build the law and run it**, with a runner from `harness` or a loop of your own.
3. **Print the numbers** the page quotes.
4. **Draw** only when `options.figure` is set.
5. **`require` every claim** the page makes. A false one returns an error, so CI fails.

Mark the part a page should show with `// --8<-- [start:name]` and `// --8<-- [end:name]`, and include it with
`--8<-- "orientate-examples/examples/file.rs:name"`.
