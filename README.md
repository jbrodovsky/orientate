# orientate

Embedded GNC guidance and path following in Rust, written the way the math is written.

> **Status:** placeholder, not yet published. The workspace, CI, lint policy and design
> philosophy are in place; the crate builds for desktop and bare-metal targets, but no guidance
> law is implemented yet. See the [roadmap](#roadmap).

## Thesis

**orientate** is the guidance layer of an open GNC stack, written the way the math is written. Guidance turns a mission into setpoints: given where the vehicle is and where it should go, it computes the course, heading, acceleration or position command for the next step. Guidance laws never know what vehicle they steer; a line-of-sight law is the same code on a boat, a rover and a fixed-wing aircraft. One `no_std`, allocation-free, panic-free API runs from a desktop simulation to a flight controller.

It sits between its two companions:

```
estimate  ──  where am I?          state estimate
orientate ──  where should I go?   setpoints
regulate  ──  what do I command?   actuator commands
```

[`estimate`](https://github.com/jbrodovsky/estimate) supplies the vehicle state, `orientate` produces setpoints, and [`regulate`](https://github.com/jbrodovsky/regulate) tracks them. The three share conventions (`no_std`, static dispatch, descriptive names, unchanged-on-error contracts), so a full GNC loop is three crates calling each other with nothing in between.

**Positioning:** the onboard half of guidance, done properly for embedded targets. Global planning is well served by crates such as [`pathfinding`](https://crates.io/crates/pathfinding) on a companion computer; what runs on the flight controller (following the plan safely in wind, sequencing waypoints, homing on a target) has no coherent `no_std` home in Rust today.

## Scope and non-goals

Scope is **onboard guidance**: turning waypoints, trajectories and targets into bounded, finite setpoints, one step at a time, for any vehicle: aircraft, multirotors, surface and underwater vessels, ground robots.

Non-goals for v1, stated up front to prevent scope creep:

- Global graph planning (A*, D*, RRT, PRM). That runs on the companion computer, using the `pathfinding` crate; `orientate` follows the result
- State estimation. That is `estimate`'s job
- Low-level control. That is `regulate`'s job; `orientate` stops at the setpoint
- Optimization-based trajectory generation (minimum-snap with corridors, MPC-based guidance)
- Vehicle-specific models and autopilot modes. These belong in downstream crates, or in `orientate-sim` as examples

## Design principles

1. **Math-first API.** Code reads like the equations, with descriptive names (`cross_track_error`, `lookahead_distance`, `navigation_constant`, `time_step`, not `e`, `delta`, `n`, `dt`). Each guidance law's rustdoc states its equation next to the code that implements it.
2. **Embedded first, no heap.** The core is `no_std` and never allocates; missions and trajectories live in fixed-capacity storage chosen at compile time. CI builds it for `thumbv7em-none-eabihf` on every PR.
3. **Safety first.** Every setpoint is finite and within its limits (turn rate, acceleration, speed). A NaN in a position or waypoint returns `GuidanceError::NonFinite` instead of steering the vehicle; a full mission returns `CapacityExceeded` instead of overwriting memory; and a step that returns `Err` leaves the guidance state unchanged, so the caller can hold the last setpoint or fall back to loiter.
4. **Plain-data contracts.** `Waypoint` and `Trajectory` are the contract with the companion computer: plain, fixed-size data with no planner types attached, so they cross a serial link or a message bus unchanged.
5. **Static dispatch.** Generic, monomorphized code; no `dyn Guidance`. Deterministic timing on the flight controller.
6. **Correctness is verified, not claimed.** Every guidance law ships with tests against analytic results and simulated scenarios with wind, current and maneuvering targets.

## Architecture

Three layers, each depending only on the one below: **contracts** (waypoints, trajectories), **guidance laws** (path following, proportional navigation), and **missions** (sequencing guidance laws over a plan). The trait sketch below is a starting point, not a commitment; [docs/design.md](docs/design.md) records what is decided.

```rust
pub trait Guidance {
    type VehicleState;                   // a state estimate from `estimate`
    type Setpoint;                       // what `regulate` tracks: course, acceleration, position
    fn update(
        &mut self,
        vehicle: &Self::VehicleState,
        time_step: Self::Scalar,
    ) -> Result<Self::Setpoint, GuidanceError>;
}
```

- **Time is explicit.** Guidance is discrete-time and takes the time step on every update; a non-positive step is a `GuidanceError`, not a division by zero.
- **Setpoints match `regulate`'s inputs.** The output types are chosen so they feed a `regulate` controller directly.
- **Frames are in the type.** Local NED and ENU positions are distinct types, so a waypoint in one frame can't be followed in the other by accident.

### Crate layout

```
orientate/       core: waypoints, missions, guidance laws, GuidanceError (no_std, no heap)
orientate-sim/   desktop guidance simulator: vehicles, wind and current, metrics (unpublished)
xtask/           repository tooling (`cargo xtask doc-lint`)
docs/            user guide (MkDocs); docs/design.md records design decisions
```

## Feature flags

| Flag      | Default | Enables                                                  |
| --------- | ------- | -------------------------------------------------------- |
| `std`     | on      | `std` support                                            |
| `libm`    | off     | float math for `no_std` targets                          |
| `serde`   | off     | serialization of waypoints and trajectories (planned)    |

There is deliberately no `alloc` feature.

**Enforcement:** clippy denies `unwrap`, `expect`, `panic`, unchecked indexing, lossy `as` casts and unchecked integer arithmetic in the core, and `unsafe` is forbidden workspace-wide.

## Roadmap

### v0.1

| Building block          | Details                                                                                  |
| ----------------------- | ---------------------------------------------------------------------------------------- |
| Waypoint and Trajectory | Shared plain-data types: the contract with the companion computer                         |
| Waypoint sequencing     | Acceptance radius and leg-plane switching, loiter (time and turns), explicit mission state |
| Path following          | LOS and integral LOS with current and wind compensation, pure pursuit, vector field guidance for lines and orbits |
| Proportional navigation | True, pure and augmented PN for intercept and homing, with acceleration limits            |
| Trajectory generation   | Minimum-jerk and trapezoidal velocity profiles                                            |

The output of every v0.1 building block is a setpoint that `regulate` consumes.

### Later

- Dubins paths for turn-radius-limited vehicles
- Formation and leader-follower guidance
- Optimal guidance laws for terminal-angle constraints

## Verification strategy

Every guidance law merges only with evidence that it does what its equation says.

- **Analytic ground truth:** LOS cross-track error converges at the predicted rate; ILOS removes the steady-state error under a constant current; PN gives zero miss distance against a non-maneuvering target; generated trajectories meet their boundary conditions and limits.
- **Simulated scenarios:** cross-track error, miss distance and time to waypoint in `orientate-sim`, with wind, current and maneuvering targets.
- **Safety properties:** property-based tests (`proptest`) that setpoints stay finite and within limits for any finite input, that missions never index past their capacity, and that a failed step leaves the guidance state unchanged.
- **Embedded:** the `no_std` bare-metal build and the panic lints above.

## Layout

```
orientate/       core crate (no_std, no heap): waypoints, missions, guidance laws, GuidanceError
orientate-sim/   desktop guidance simulator (unpublished)
xtask/           repository tooling (`cargo xtask doc-lint`)
docs/            user guide (MkDocs); docs/design.md records design decisions
mkdocs.yml       docs site config
```

Preview the docs with `uvx --with-requirements docs/requirements.txt mkdocs serve`.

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
