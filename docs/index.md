# orientate { .crate-title }

<div class="crate-hero" markdown>

![orientate: Guidance in Rust. Written the way the math is written.](assets/brand/banner-light.svg#only-light)
![orientate: Guidance in Rust. Written the way the math is written.](assets/brand/banner-dark.svg#only-dark)

[Read the design](design.md){ .md-button .md-button--primary }
[API reference](https://docs.rs/orientate){ .md-button }
[crates.io](https://crates.io/crates/orientate){ .md-button }

</div>

Guidance in Rust, written the way the math is written: waypoints, trajectories and guidance laws
that don't care what the state is.

Guidance turns a plan into setpoints. The core works on any configuration space with a vector
tangent space: vectors $q \in \mathbb{R}^N$, whatever their axes mean, and orientations on
$SO(3)$, and returns a position with velocity and acceleration feedforward for
a controller to track. The core is `no_std`, never allocates and never panics.

!!! warning "Status: v0.3.0"
    v0.3.0 is the latest tagged release; [crates.io](https://crates.io/crates/orientate) shows
    the published version. This guide describes `main`, which is ahead of it: see `[Unreleased]`
    in the [changelog](https://github.com/jbrodovsky/orientate/blob/main/CHANGELOG.md).
    Trajectory generation in $N$ dimensions is in place (straight-line and orientation segments
    with per-axis limits, cubic and quintic via points, a sampler, and waypoint sequencing,
    verified on a 2-link arm sim), vehicle path following (LOS, ILOS, pure pursuit, vector
    field, loiter, Dubins paths and leader-follower formation on a unicycle sim), and homing
    (pure, true and augmented PN, plus terminal-angle guidance).

## Install

The latest release, with `nalgebra` for the vectors in its API:

```bash
cargo add orientate nalgebra
```

`main`, as this guide describes it, until its changes are released:

```bash
cargo add orientate --git https://github.com/jbrodovsky/orientate
```

For a `no_std` target, add `--no-default-features`. The API reference for each release is on
[docs.rs](https://docs.rs/orientate); for `main`, run `cargo doc -p orientate --open` in a
checkout.

## An example law

The minimum-jerk profile between configurations $q_0$ and $q_f$ at rest, over duration $T$ with
$\tau = t / T$, works the same for any $N$:

$$
q(t) = q_0 + (q_f - q_0)\left( 10\tau^3 - 15\tau^4 + 6\tau^5 \right)
$$

## Roadmap

| Milestone | Scope |
|---|---|
| v0.1.0 | Generic core: contracts, design decisions, sim plant, property tests |
| v0.2.0 | N-axis trajectory generation and sampling, waypoint sequencing; first publish |
| v0.3.0 | Vehicle path following: LOS / ILOS, pure pursuit, vector field |
| v0.4.0 | Homing (proportional navigation) and advanced vehicle guidance |

Global planning, inverse kinematics, dynamics and collision checking stay out of scope.
