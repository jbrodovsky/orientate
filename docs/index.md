# orientate { .crate-title }

<div class="crate-hero" markdown>

![orientate: Guidance in Rust. Written the way the math is written.](assets/brand/banner-light.svg#only-light)
![orientate: Guidance in Rust. Written the way the math is written.](assets/brand/banner-dark.svg#only-dark)

[Get started](getting-started.md){ .md-button .md-button--primary }
[Guidance laws](guidance/index.md){ .md-button }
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

## What it does

At every step, a guidance law reads where the system is and returns where it should be next:

$$
s_k = g(x_k, \Delta t_k).
$$

Two operations describe the space the system moves in: the difference $q \boxminus q_0$ between two configurations, and the
step $q_0 \boxplus \delta$ from one. A minimum-jerk move, for example, is

$$
q(t) = q_0 \boxplus \left( 10\tau^3 - 15\tau^4 + 6\tau^5 \right) (q_f \boxminus q_0), \qquad \tau = t / T.
$$

On vectors these are plus and minus. On orientations they give the shortest turn. The law is written once, and works for
both, and for [a space of your own](examples/planar-pose.md).

```rust
--8<-- "orientate-examples/examples/segments.rs:segment"
```

![Position, velocity and speed over its limit for three axes](examples/figures/segments.svg)

## Where to go

| | |
|---|---|
| [**Getting started**](getting-started.md) | install it, and run a first program |
| [**Concepts**](concepts/guidance.md) | what guidance is, configuration spaces, and the interface every law shares |
| [**Guidance laws**](guidance/index.md) | the theory of each law, with an example and a plot |
| [**Examples**](examples/index.md) | an arm, a vehicle, a rotating body, and firmware |
| [**Design decisions**](design.md) | why it is built the way it is |

## Principles

- **Generic over the state.** The core never knows what moves, and the scalar is `f32` or `f64`.
- **Embedded first.** `no_std`, no heap, and tested on a bare-metal target.
- **No surprises.** Library code never panics. A NaN returns an error, and a failed update changes nothing.
- **Verified.** Laws are tested against analytic results, and every figure here comes from code that CI runs.

## Scope

orientate is the online half of guidance. It starts at a waypoint, trajectory or path, and stops at a setpoint. Global planning,
inverse kinematics, dynamics and collision checking stay out of scope. State estimation is
[estimate](https://jbrodovsky.github.io/estimate/), and control is [regulate](https://jbrodovsky.github.io/regulate/).

## Roadmap

| Milestone | Scope |
|---|---|
| v0.1.0 | Generic core: contracts, design decisions, sim plant, property tests |
| v0.2.0 | N-axis trajectory generation and sampling, waypoint sequencing; first publish |
| v0.3.0 | Vehicle path following: LOS / ILOS, pure pursuit, vector field |
| v0.4.0 | [Homing](guidance/pronav.md) ([proportional navigation](guidance/pronav.md), [terminal angle](guidance/terminal-angle.md)) and advanced vehicle guidance ([Dubins paths](guidance/dubins.md), [formation](guidance/formation.md)) |
