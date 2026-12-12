# Design decisions

This file records the decisions that shape the code. Decisions inherited from
[`estimate`](https://github.com/jbrodovsky/estimate/blob/main/docs/design.md) and
[`regulate`](https://github.com/jbrodovsky/regulate/blob/main/docs/design.md) are marked as such;
the three crates are meant to feel like one stack.

## Resolved

1. **Workspace shape (inherited):** a `no_std` core crate (`orientate`), an unpublished
   desktop crate built on top of it (`orientate-sim`), and `xtask` for repository tooling. The
   same lint policy, doc-comment template, CI jobs and `justfile` as `estimate` and `regulate`.
2. **Errors (inherited):** one non-generic `GuidanceError` (`Copy`, `Eq`, `#[non_exhaustive]`,
   payloads only `usize`). New variants land with the guidance law that returns them.
3. **Unchanged-on-error contract (inherited):** a guidance law that returns `Err` leaves its
   state (active waypoint, cross-track integral, loiter timer) bit-identical.
4. **Naming (inherited):** descriptive names (`cross_track_error`, `lookahead_distance`,
   `navigation_constant`), never bare math symbols. Docs give the symbol next to the name.
5. **Static dispatch (inherited):** no `dyn Guidance`; requirements live on the `impl`.
6. **No heap:** unlike `estimate` and `regulate`, there is no `alloc` feature. Missions and
   trajectories use fixed-capacity storage, and a full one returns `CapacityExceeded`.
7. **Scope boundary:** global graph planning runs on the companion computer (the `pathfinding`
   crate). `orientate` starts at the uploaded `Waypoint` / `Trajectory` and ends at a setpoint
   that `regulate` consumes.
8. **Explicit time step (inherited from `regulate`):** guidance takes `time_step` on every
   update.
9. **Domain-generic core (#1, #33).** The core works in an $N$-dimensional configuration space,
   `nalgebra::SVector<T, N>`: $N = 2$ or $3$ for a vehicle position, $N = 6$ or $7$ for the
   joints of a robot arm. `Waypoint`, `Trajectory` and `Setpoint` don't know what moves.
   Vehicle laws (LOS, pure pursuit, vector field, PN) live in the `vehicle` module, built on the
   core.
10. **Frames (#1).** Core types carry no frame or space tag. A configuration is a plain
    `SVector<T, N>`, and the caller states its meaning (NED position, ENU position, joint
    angles) in their own types and docs. A phantom space parameter on every core type was
    rejected: it adds a type parameter to every signature for a mistake that is rare inside one
    application. The `vehicle` module (v0.3) adds typed local positions (`Ned`, `Enu`) so a
    waypoint in one frame can't be followed in the other, with explicit conversions. Those types
    are defined here as plain data, not imported from `estimate`, so our releases never wait on a
    sibling's (#31).
11. **Math backend (#2).** `nalgebra` is the math backend and is part of the public API. The
    scalar is generic, `T: RealField + Copy`, so `f32` targets (Cortex-M4F) and `f64` desktops
    run the same code; the crate is tested with both. `Copy` keeps every core type `Copy` plain
    data. `nalgebra/libm` is always on, because without
    `std` or `libm` the floats don't implement `RealField` and a `no_std` build would be unusable;
    `std` adds `nalgebra/std` and the platform's math. The scaffold's separate `libm` feature is
    removed (it would have been a required switch with no valid off state).
12. **Fixed-capacity storage (#3).** An in-house array plus length (`[E; CAP]` and `len`),
    private to the crate, instead of `heapless::Vec`. What the core needs is small (push, clear,
    a slice of the filled entries), it needs no `unsafe`, and it keeps a 0.x crate out of the
    tree. Public types expose slices (`&[E]`), never the storage type, so switching to
    `heapless` later is not a breaking change. Unused slots hold a filler value, which is why
    entries are `Copy`.
13. **The `Guidance` trait (#4).** One trait for every law, with three associated types:
    `Scalar` (`RealField + Copy`), `State` (what the law reads: a configuration, a vehicle state,
    a target track) and `Setpoint` (what it commands). Methods are `update(&mut self, state,
    time_step) -> Result<Setpoint, GuidanceError>` and `reset(&mut self)`. The scalar is an
    associated type rather than a parameter because a law instance only ever runs in one scalar,
    and it keeps generic bounds short (`G: Guidance`). The setpoint is per law, because a course
    command and a joint trajectory sample are different things; the core provides one shared
    plain-data type, `Setpoint<T, N>` (position, velocity, acceleration with feedforward), that
    every configuration-space law returns. Vehicle laws define their own (course, lateral
    acceleration). Matching `regulate`'s inputs is checked when the two are wired together in
    `orientate-sim`, not by a type dependency.
14. **Validated plain data.** `Waypoint` and `Trajectory` are `Copy` plain data with private
    fields and getters: their constructors check finiteness and ranges once, so every consumer
    can rely on them. `Setpoint` is output, so its fields are public.
15. **Acceptance in $N$ dimensions.** A waypoint is reached when the Euclidean distance
    $\lVert q - q_i \rVert \le R$. For a robot arm with mixed joint units (radians and
    meters), scale the axes before building waypoints, or use a per-axis tolerance once one is
    needed (an additive change).

## Public dependencies (#28)

Policy: `nalgebra` (and the `simba` `RealField` trait it brings) is an accepted public dependency;
orientate stays 0.x until nalgebra reaches 1.0, or until a specific nalgebra 0.x is pinned and
declared the 1.0 base (James's call, #29). Every other pre-1.0 crate stays private or behind an
opt-in feature. Keep this table current.

| Crate | Version | Public? | Note |
|---|---|---|---|
| `nalgebra` | 0.35 | Yes | Accepted. `SVector` and `RealField` in signatures |
| `simba` | 0.10 (via nalgebra) | Yes, through `RealField` | Accepted with nalgebra |
| `num-traits`, `libm` | 0.2 (via nalgebra) | No | Transitive only |
| `heapless` | not used | No | Replaced by in-house storage (decision 12) |
| `serde` | 1.x, planned | Behind `serde` feature | Stable, fine (#23) |
| `proptest` | 1.x | Dev only | Not part of the API |
| `estimate`, `regulate` | not used | No | Shared types are duplicated as plain data (#31) |

## Open

- **Waypoint wire format.** Whether `Waypoint` and `Trajectory` derive `serde` behind a feature,
  and whether the `vehicle` waypoint aligns with MAVLink mission items (#23, v0.2).

## Constraints

- `no_std`, allocation-free, panic-free core. Enforced by clippy (`unwrap_used`, `expect_used`,
  `panic`, `indexing_slicing` denied) and a bare-metal CI build.
- Static dispatch only; no `dyn Guidance`.
- Public docs follow one template (summary, `# Arguments`, `# Returns`, `# Errors`, a runnable
  `# Examples`), set out in AGENTS.md and enforced by `cargo xtask doc-lint` in CI.
