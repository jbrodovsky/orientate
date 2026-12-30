<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jbrodovsky/orientate/main/docs/assets/brand/banner-dark.svg">
    <img alt="orientate: Guidance in Rust. Written the way the math is written." src="https://raw.githubusercontent.com/jbrodovsky/orientate/main/docs/assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/orientate"><img alt="crates.io" src="https://img.shields.io/crates/v/orientate?style=flat-square&logo=rust&color=1C7A4F"></a>
  <a href="https://docs.rs/orientate"><img alt="docs.rs" src="https://img.shields.io/docsrs/orientate?style=flat-square&logo=docsdotrs&label=docs.rs"></a>
  <a href="https://github.com/jbrodovsky/orientate/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/jbrodovsky/orientate/ci.yml?branch=main&style=flat-square&logo=github&label=CI"></a>
  <a href="https://jbrodovsky.github.io/orientate/"><img alt="user guide" src="https://img.shields.io/badge/guide-GitHub%20Pages-1C7A4F?style=flat-square&logo=materialformkdocs&logoColor=white"></a>
  <a href="https://docs.rs/orientate"><img alt="no_std, allocation-free" src="https://img.shields.io/badge/no__std-allocation--free-1C7A4F?style=flat-square"></a>
  <a href="https://github.com/jbrodovsky/orientate/blob/main/rust-toolchain.toml"><img alt="MSRV" src="https://img.shields.io/crates/msrv/orientate?style=flat-square&label=MSRV"></a>
  <a href="https://github.com/jbrodovsky/orientate#license"><img alt="license" src="https://img.shields.io/crates/l/orientate?style=flat-square"></a>
</p>

# orientate

Guidance in Rust, written the way the math is written: waypoints, trajectories and guidance laws
that don't care what the state is.

> **Status:** v0.5.0 is on [crates.io](https://crates.io/crates/orientate). The core builds for desktop and bare-metal targets and generates trajectories in $N$
> dimensions and on $SO(2)$/$SO(3)$: straight-line and orientation segments with per-axis limits,
> cubic and quintic via points, the sampler that plays them back, and waypoint sequencing,
> verified on a 2-link arm sim. Vehicles follow planar lines and orbits by LOS, ILOS, pure pursuit or
> vector field (project a 3-D state onto the horizontal plane for the path law and command the
> third axis separately; see the `vehicle` module docs), loiter for a time or a number of turns, follow shortest Dubins paths, and track a
> leader in formation, verified on a unicycle sim with wind and current. Homing laws (pure, true
> and augmented PN, plus energy-optimal terminal-angle guidance) are verified in 2D and 3D against
> maneuvering targets. See the [roadmap](#roadmap).

## Install

The latest published release, from crates.io, with `nalgebra` for the vectors in its API:

```bash
cargo add orientate nalgebra
```

Or from `main` on GitHub:

```bash
cargo add orientate --git https://github.com/jbrodovsky/orientate
```

For a `no_std` target, turn the default features off (`cargo add orientate --no-default-features`);
see [Feature flags](#feature-flags). The API reference for each release is on
[docs.rs](https://docs.rs/orientate); for `main`, run `cargo doc -p orientate --open` in a checkout.

## Thesis

**orientate** turns a plan into setpoints, one step at a time. Given where a system is and where
it should go, a guidance law computes the reference a controller tracks next.

That math doesn't care what the state means. A waypoint, a trajectory, a trapezoidal velocity
profile or a minimum-jerk blend is the same whether the coordinates are a position, the joint
angles of an arm or any other set of axes. So the core is generic over the state and over the
scalar (`f32` or `f64`), and the `Guidance` trait puts no constraint on what a law reads. One
`no_std`, allocation-free, panic-free API runs from a desktop simulation to a microcontroller.

Domain-specific laws (vehicle path following, Dubins paths, formation and homing) live in their own
module, built on the generic core rather than shaping it.

**Positioning:** the online half of guidance, done properly for embedded targets. Global planning
is well served by crates such as [`pathfinding`](https://crates.io/crates/pathfinding); what runs
in the control loop (following the plan, sequencing waypoints, generating smooth, limited
trajectories) has no coherent `no_std` home in Rust today.

**Companions:** [`estimate`](https://github.com/jbrodovsky/estimate) (state estimation) and
[`regulate`](https://github.com/jbrodovsky/regulate) (control) follow the same conventions
(`no_std`, static dispatch, descriptive names, unchanged-on-error contracts). `orientate`'s
`Configuration` trait builds directly on `estimate::manifold::Manifold`, sharing its $\mathbb{R}^n$,
$SO(2)$ and $SO(3)$ implementations so state estimates feed guidance laws directly.

## Scope and non-goals

Scope is **online guidance**: turning waypoints, trajectories and targets into bounded, finite
setpoints, one step at a time, for any state.

Non-goals for v1, stated up front to prevent scope creep:

- Global graph and sampling-based planning (A*, D*, RRT, PRM). That runs on the companion
  computer; `orientate` follows the result
- Inverse kinematics. Mapping a Cartesian goal to joint angles belongs in the arm's own crate;
  `orientate` takes joint-space waypoints
- Robot and vehicle dynamics models. Guidance is kinematic; dynamics belong in the controller or
  the platform's crate, or in `orientate-examples` as examples
- Collision checking. The planner guarantees a collision-free path; `orientate` follows it
- State estimation. That is `estimate`'s job
- Low-level control. That is `regulate`'s job; `orientate` stops at the setpoint
- Optimization-based trajectory generation (minimum-snap with corridors, MPC-based guidance)
- Domain-specific mission logic (autopilot modes, robot task planners)

## Design principles

1. **Math-first API.** Code reads like the equations, with descriptive names
   (`acceptance_radius`, `lookahead_distance`, `navigation_constant`, `time_step`, not `r`,
   `delta`, `n`, `dt`). Each guidance law's rustdoc states its equation next to the code that
   implements it.
2. **Generic where the math is.** Configuration-space laws are written once over a small
   `Configuration` trait extending `estimate::manifold::Manifold` ($q \boxminus q_0$ and
   $q_0 \boxplus \delta$), implemented for `OVector<T, D>` (`SVector<T, N>`), `So2<T>`, and
   `So3<T, P>` (`Right` body-frame or `Left` world-frame), for any real scalar; only what is
   genuinely vehicle-specific lives in `vehicle`.
3. **Embedded first, no heap.** The core is `no_std` and never allocates; trajectories and
   waypoint sequences live in fixed-capacity storage chosen at compile time. CI builds it for
   `thumbv7em-none-eabihf` on every PR.
4. **Safety first.** Every setpoint is finite and within its limits. A NaN in a configuration or
   waypoint returns `GuidanceError::NonFinite` instead of moving the system; a full trajectory
   returns `CapacityExceeded` instead of overwriting memory; and a call that returns `Err` leaves
   the guidance state unchanged, so the caller can hold the last setpoint or fall back.
5. **Plain-data contracts.** `Waypoint`, `Trajectory` and `Setpoint` are the contract with the
   companion computer and the controller: `Copy`, fixed-size data with no planner types
   attached, so they cross a serial link or a message bus unchanged.
6. **Static dispatch.** Generic, monomorphized code; no `dyn Guidance`. Deterministic timing on
   the controller.
7. **Correctness is verified, not claimed.** Every guidance law ships with tests against
   analytic results and simulated closed-loop scenarios.

## Architecture

Three layers, each depending only on the one below: **contracts** (`Waypoint`, `Trajectory`,
`Setpoint`), **guidance laws** (trajectory generation and sampling in the core, path following
and homing in `vehicle`), and **sequencing** (waypoint sequences over a plan).
[docs/design.md](docs/design.md) records each decision and why.

```rust
pub trait Guidance {
    type Scalar: RealField + Copy;      // f32 or f64
    type State;                         // what the law reads: anything
    type Setpoint;                      // what it commands: Setpoint<C>, a course, an acceleration
    fn update(
        &mut self,
        state: &Self::State,
        time_step: Self::Scalar,
    ) -> Result<Self::Setpoint, GuidanceError>;
    fn reset(&mut self);
}
```

- **Time is explicit.** Guidance is discrete-time and takes the time step on every update; a
  non-positive step is a `GuidanceError`, not a division by zero.
- **One shared setpoint for configuration space.** `Setpoint<C>` carries position, velocity
  and acceleration feedforward, the input a tracking controller wants, for any
  `C: Configuration`: joint angles, a position, or an orientation with body rates. Vehicle laws
  return their own setpoints.
- **Frames are the caller's.** No type carries a frame tag, in the core or in `vehicle`: a
  position is a plain `SVector`, and the caller states whether its axes are north and east,
  east and north, or joint angles.

### Crate layout

```
orientate/           core: Guidance, Setpoint, Waypoint, Trajectory, GuidanceError; vehicle laws (no_std, no heap)
orientate-examples/  worked examples, the plants they move, metrics and figures; firmware/ runs one on a Cortex-M4F (unpublished)
xtask/               repository tooling (`cargo xtask doc-lint`)
docs/                user guide (MkDocs); docs/design.md records design decisions
```

### Examples

The [user guide](https://jbrodovsky.github.io/orientate/) has a page for each guidance law, with its theory, a runnable
example and a plot, and longer examples that close the loop:

| Example | Shows |
|---|---|
| `two_link_arm` | joint-space moves within limits; stopping at waypoints against passing through |
| `patrol` | a mission with a loiter in gusting wind, flown by four path-following laws |
| `attitude_slew` | pointing a rigid body at a list of targets, within body-rate limits |
| `planar_pose` | a configuration space of your own |
| `orientate-examples/firmware` | the patrol's guidance on a Cortex-M4F, in `f32`, under QEMU |

Run one with `cargo run -p orientate-examples --example patrol`. Add `-- --figure` to redraw its plots.

## Feature flags

| Flag      | Default | Enables                                                  |
| --------- | ------- | -------------------------------------------------------- |
| `std`     | on      | `std` support and the platform's float math              |
| `serde`   | off     | `Serialize` and `Deserialize` for `Waypoint`, `Trajectory`, `TrajectoryPoint`, `Setpoint`, `Mission`, `SwitchingRule` and the vehicle plain-data types (`VehicleState`, `Turn`, `CourseSetpoint`, `Pose2`, `DubinsWord`, `FormationOffset`, `LeaderState`, `FormationState`, `Engagement`, `AccelerationSetpoint`, `AugmentationBase`), without `std` |

Without `std`, float math comes from `libm`, always on. There is deliberately no `alloc` feature.
With `serde`, validated types are checked as they are read, exactly as their constructors check
them, a quaternion that is not unit length is refused, and a `Trajectory` reads into its fixed
capacity without allocating.

**Dependencies:** [`nalgebra`](https://nalgebra.org) and
[`estimate`](https://github.com/jbrodovsky/estimate) (unconditionally `no_std`, for `Manifold`,
`So2` and `So3`) are the runtime dependencies and are part of the public API. orientate stays 0.x
until its public dependencies reach 1.0 (docs/design.md, "Public dependencies").

**Enforcement:** clippy denies `unwrap`, `expect`, `panic`, unchecked indexing, lossy `as` casts
and unchecked integer arithmetic in the core, and `unsafe` is forbidden workspace-wide.

## Roadmap

| Milestone | Scope |
|---|---|
| v0.1.0 | Generic core: the `Guidance` trait, `Setpoint`, `Waypoint`, `Trajectory`, design decisions, a double-integrator sim plant and the property-test harness |
| v0.2.0 | N-axis trajectory generation (minimum jerk, trapezoidal with per-axis limits, time-synchronized axes, cubic and quintic via points, SO(3) orientation), a trajectory sampler, waypoint sequencing, a 2-link arm sim; first crates.io publish |
| v0.3.0 | Vehicle path following: LOS and ILOS with wind and current compensation, pure pursuit, vector field for lines and orbits, loiter, a unicycle sim with wind and current drift |
| v0.4.0 | Homing and advanced vehicle guidance: pure, true and augmented PN, Dubins paths, formation, terminal-angle guidance |
| v1.0.0 | Stable API, once every public dependency is 1.0 |

## Verification strategy

Every guidance law merges only with evidence that it does what its equation says.

- **Analytic ground truth:** generated trajectories meet their boundary conditions and limits;
  LOS cross-track error converges at the predicted rate; ILOS removes the steady-state error
  under a constant current; PN gives zero miss distance against a non-maneuvering target.
- **Simulated scenarios:** tracking error on an N-axis double integrator and a 2-link arm;
  cross-track error, miss distance and time to waypoint for vehicles, with wind, current and
  maneuvering targets, all in `orientate-examples`.
- **Safety properties:** property-based tests (`proptest`) that setpoints stay finite and within
  limits for any finite input, that fixed-capacity storage never indexes past its capacity, and
  that a failed call leaves the guidance state unchanged.
- **Embedded:** the `no_std` bare-metal build and the panic lints above.

## Layout

```
orientate/           core crate (no_std, no heap): contracts, guidance laws, GuidanceError
orientate-examples/  worked examples, the simulators that generate their data, and firmware (unpublished)
xtask/               repository tooling (`cargo xtask doc-lint`)
docs/                user guide (MkDocs); docs/design.md records design decisions
mkdocs.yml           docs site config
```

Preview the docs with `just serve`, which runs
`uvx --with-requirements docs/requirements.txt mkdocs serve --strict`.

## Running the full CI locally

To use or change `orientate`, you need [Rust](https://rustup.rs) and the linker that its installer
asks for (on Ubuntu, `sudo apt install build-essential`): `cargo build` and `cargo test` need
nothing else. The tools below are optional. With all of them, `just ci` runs every job of
[`ci.yml`](.github/workflows/ci.yml) on your computer, the embedded ones included, and each recipe
also runs alone. The commands are for Ubuntu, and the recipes need a Linux with bash and coreutils,
for `timeout` around the emulator.

| Tool | Recipes that need it | Install |
|---|---|---|
| [just](https://github.com/casey/just) | all of them | `cargo install --locked just` |
| [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) | `just deny`, `just audit` | `cargo install --locked cargo-deny` |
| [cargo-tarpaulin](https://github.com/xd009642/tarpaulin) | `just coverage` | `cargo install --locked cargo-tarpaulin` |
| [uv](https://docs.astral.sh/uv/) | `just user-guide`, `just serve` | from its site |
| GNU `size` | `just bare-metal`, for the size of the firmware | `sudo apt install binutils` |
| [QEMU](https://www.qemu.org) | `just qemu`: the patrol firmware on an emulated Cortex-M4F | `sudo apt install --no-install-recommends qemu-system-arm` |

The ARM builds need no cross compiler: [`rust-toolchain.toml`](rust-toolchain.toml) adds the
`thumbv7em-none-eabihf` target with the first `cargo` command, and Rust's own linker links the
firmware, so there is no `arm-none-eabi-gcc` to install.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the code rules and
the pull request checklist. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citing

If you use orientate in research, please cite it. [CITATION.cff](CITATION.cff) has the metadata,
and GitHub's "Cite this repository" button exports it as BibTeX or APA.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
