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

## Open

- **`Guidance` trait shape.** The README sketch is a starting point. To settle with the first
  LOS implementation: whether the setpoint type is per law or shared, and whether the scalar is
  an associated type or a parameter.
- **Fixed-capacity storage.** `heapless::Vec` (a small, well-audited dependency) or an in-house
  array plus length.
- **Waypoint wire format.** Whether `Waypoint` and `Trajectory` derive `serde` behind a feature,
  and whether to align their fields with MAVLink mission items.
- **Frames.** How NED, ENU and geodetic positions are typed, and whether that type is shared
  with `estimate`.

## Constraints

- `no_std`, allocation-free, panic-free core. Enforced by clippy (`unwrap_used`, `expect_used`,
  `panic`, `indexing_slicing` denied) and a bare-metal CI build.
- Static dispatch only; no `dyn Guidance`.
- Public docs follow one template (summary, `# Arguments`, `# Returns`, `# Errors`, a runnable
  `# Examples`), set out in AGENTS.md and enforced by `cargo xtask doc-lint` in CI.
