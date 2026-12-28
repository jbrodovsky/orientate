# Design decisions

This file records the decisions that shape the code. Decisions inherited from
[`estimate`](https://github.com/jbrodovsky/estimate/blob/main/docs/design.md) and
[`regulate`](https://github.com/jbrodovsky/regulate/blob/main/docs/design.md) are marked as such;
the three crates are meant to feel like one stack.

## Resolved

1. **Workspace shape (inherited):** a `no_std` core crate (`orientate`), an unpublished
   examples crate built on top of it (`orientate-examples`), and `xtask` for repository tooling.
   The examples crate holds the worked examples and the plants that generate their simulated
   data; it needs `std` and never ships, so its dependencies stay out of the core's tree. It
   replaced `orientate-sim` (2026-12-16) to match `estimate-examples`. The same lint policy,
   doc-comment template, CI jobs and `justfile` as `estimate` and `regulate`.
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
    application. Typed local positions (`Ned`, `Enu`) were planned for the `vehicle` module;
    decision 24 dropped them, so vehicle positions are plain vectors too.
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
    every configuration-space law returns (`Setpoint<C>` since decision 27). Vehicle laws define their own (course, lateral
    acceleration). Matching `regulate`'s inputs is checked when the two are wired together in
    `orientate-examples`, not by a type dependency.
14. **Validated plain data.** `Waypoint` and `Trajectory` are `Copy` plain data with private
    fields and getters: their constructors check finiteness and ranges once, so every consumer
    can rely on them. `Setpoint` is output, so its fields are public.
15. **Acceptance in $N$ dimensions.** A waypoint is reached when the Euclidean distance
    $\lVert q - q_i \rVert \le R$. For a robot arm with mixed joint units (radians and
    meters), scale the axes before building waypoints, or use a per-axis tolerance once one is
    needed (an additive change).
16. **Concrete spaces, shared time scaling (#36, #38).** *Reversed by decision 27.* There is no configuration-space or
    manifold trait. $\mathbb{R}^N$ segments work on `SVector<T, N>`, and $SO(3)$ gets its own
    segment on nalgebra's `UnitQuaternion` (#38). What they share is the scalar `TimeScaling`
    and the `Reference` trait, so one sampler runs either. A trait over spaces was rejected for
    now: it would overlap `estimate`'s `Manifold` and reopen #31, and the shared piece, a scalar
    $s(t)$, already keeps every axis in sync. Nothing waits on a Lie groups crate. Decided by
    James, 2026-12-12.
17. **Time scalings.** `TimeScaling` maps $t \in [0, T]$ to $s \in [0, 1]$ rest to rest,
    holds the boundary outside, and reports `peak_rate` and `peak_acceleration`, bounds on
    $|\dot{s}|$ and $|\ddot{s}|$. Segments use the peaks to reject, at construction, any move
    whose velocity or acceleration would overflow, so sampling a built segment never fails for a
    finite time.
18. **Per-axis limits and synchronization (#22, #36).** A segment moves along a straight line,
    so its axes are phase-synchronized: they start, peak and finish together. Per-axis limits
    become limits on the path parameter from the axis that needs longest,
    $\dot{s}_{\max} = \min_j v_{\max,j} / |\Delta q_j|$ and
    $\ddot{s}_{\max} = \min_j a_{\max,j} / |\Delta q_j|$; that axis reaches its limit and the
    others move proportionally slower. Independent per-axis profiles that share only their start
    and end times were not built: they bend the path off the straight line.
19. **References and the sampler (#35).** `Reference` is a setpoint as a function of time
    (`duration`, `sample(t)`). Outside $[0, T)$ it holds still: the start configuration at rest
    before $t = 0$, the end configuration at rest from $T$ on. So a reference that ends in motion
    stops at $T$ instead of commanding a velocity at a fixed position, while one that starts in
    motion (a replan from the current state) keeps its velocity at $t = 0$. `Sampler<R: Reference>` is
    the one `Guidance` law that plays any reference back. It is open loop (`State = ()`). The
    first update after `new` or `reset` returns $r(0)$, because there is no previous update to
    measure $\Delta t$ from; each later update advances the clock by $\Delta t_k$, the time
    since the previous update as the trait defines it, and returns $r(t_k)$. A loop that ticks
    at $0, \Delta t, 2\Delta t, \dots$ therefore gets the reference at those times. The clock
    stops at $T$, so it never overflows and the end is held at rest.
20. **Wire format (#23).** An opt-in `serde` feature derives `Serialize` and `Deserialize` for
    `Waypoint`, `Trajectory`, `TrajectoryPoint` and `Setpoint`, through nalgebra's
    `serde-serialize-no-std`, so it needs no `std`. Deserializing a validated type goes through
    its constructor, so the invariants hold for data read off a link, and an unknown field is an
    error rather than ignored, so a misspelled optional field can't take its default. MAVLink
    mission items are out of scope (decision 24). Decided by James, 2026-12-12.
21. **Via points (#37).** `ViaPoints` wraps a `Trajectory` and samples it between points with
    piecewise Hermite polynomials, chosen by `Interpolation`: cubic matches each point's
    position and velocity ($C^1$, stored accelerations ignored), quintic matches acceleration
    too ($C^2$). The caller supplies every point's velocity (and acceleration); choosing them,
    for example by a natural spline or a heuristic, is a planner question, not one for the core.
    Reference time is measured from the first point, so absolute timestamps work, and each
    point's own time returns that point exactly. Construction checks every interval's
    coefficient bounds, so an interval too short for its change fails once, at `new`, rather
    than at some later sample. Lookup is a binary search over the points, $O(\log n)$ per
    sample with nothing cached, so `sample` stays `&self`.
22. **Orientation segments (#38).** *Since decision 27, `SlerpSegment` is
    `LinearSegment<UnitQuaternion<T>, S>` and `OrientationSetpoint` is
    `Setpoint<UnitQuaternion<T>>` (fields `position`, `velocity`, `acceleration`); the math
    below is unchanged, and a quaternion off the wire that is not unit length is now refused
    rather than normalized.* `SlerpSegment` turns from $q_0$ to $q_f$ about the fixed
    axis of the shortest rotation, $\phi = \operatorname{Log}(q_0^{-1} \otimes q_f)$ with
    $\lVert \phi \rVert \le \pi$, along any `TimeScaling`, and returns an
    `OrientationSetpoint`: a `UnitQuaternion` that rotates body-frame vectors into the fixed
    frame, with angular velocity and acceleration in the body frame (as a gyro measures them,
    and as a torque feedforward $J \dot{\omega} + \omega \times J \omega$ uses them). Because the
    body turns about $\phi$ itself, $\omega = \phi \dot{s}$ is a fixed vector in both frames, so
    per-axis body-rate limits convert to path-parameter limits exactly as for a line; a limit on
    $\lVert \omega \rVert$ instead is a scaling built with the limits divided by the angle. If
    $q_f$ is on the far hemisphere the segment ends at $-q_f$, the same rotation, so the
    quaternion stays continuous; both ends are exact. `orientate-examples` gains the matching plant,
    a rotational double integrator on $SO(3)$. With the `serde` feature `OrientationSetpoint` is
    plain data like `Setpoint` (decision 20), with the quaternion as $[x, y, z, w]$. nalgebra
    reads a `UnitQuaternion` without normalizing it, so the orientation is read through
    `UnitQuaternion::from_quaternion` instead: normalized, and an error if it is zero or not
    finite, so a quaternion off a link can't scale the vectors it rotates.
23. **Waypoint sequencing (#6).** A `Mission` is a fixed-capacity, ordered list of waypoints,
    plain data like a `Trajectory`. A `Sequencer` is the `Guidance` law that walks it: it reads
    the configuration and returns its `Progress`, an explicit state (moving along leg $i$ from
    $p_i$ to $q_i$, holding at $q_i$, complete, or aborted) that carries what the next law needs.
    Sequencing stays a layer above the laws that move the system: an arm follows each leg with a
    `LinearSegment`, a vehicle with a path follower (v0.3). Leg 0 starts at the configuration of
    the first update, since there is no previous waypoint. A waypoint is reached inside its
    acceptance radius or, under `SwitchingRule::AcceptanceRadiusOrLegPlane`, past the plane
    through it normal to the leg, $(q - q_i) \cdot (q_i - p_i) \ge 0$; the caller chooses,
    because an arm wants to stop at each waypoint and a vehicle wants to move on after a miss. A
    hold counts time from the update that reached the waypoint, not time inside the radius. One
    update makes every switch it can, so waypoints reached together are passed together.
    `abort` holds a given configuration until `reset`. There is no pause or resume, which is
    mission logic (README non-goals). A rest-to-rest segment per leg stops at every waypoint;
    passing through waypoints is what via points are for. With the `serde` feature a `Mission`
    is a sequence of waypoints, read like a `Trajectory` (decision 20): each waypoint through
    its builder, then pushed, so an uploaded mission is checked and fits its capacity.
    `SwitchingRule` serializes too, as configuration that travels with a mission.
24. **Vehicle laws on plain vectors (#7, #10 to #13).** Reverses the typed positions of
    decision 10. A vehicle law reads a `VehicleState`, a position and a ground velocity as
    `SVector<T, N>`, and the caller states the frame, as in the core. orientate stays a narrow,
    state-agnostic backend that callers adapt to their own vehicle, so domain- and frame-specific
    features are cut rather than added: no `Ned`/`Enu` types, no geodetic coordinates, no MAVLink
    mission items, and no named vehicle models (#16 is closed; `orientate-examples` models a generic
    unicycle with an additive drift velocity instead). In the plane, angles run from the first
    axis toward the second, so the course is $\chi = \operatorname{atan2}(v_2, v_1)$: the compass
    course in (north, east) and the mathematical angle in (east, north). `Turn::Positive` turns
    the same way. A path is anything that projects a position onto itself (`Path::project`,
    giving the closest point with the unit tangent and the signed curvature there). Laws read
    only that local geometry, through a `PathState` that adds the cross-track error and its
    rates, so a `Line`, an `Orbit` and a caller's own curve are followed by the same laws. Every
    law returns a `CourseSetpoint`, a course to steer and a course rate to feed forward (a
    lateral-acceleration autopilot commands $a = U \dot{\chi}_d$). The course rate limit is a
    separate filter, `CourseRateLimiter`, so a law's own state (the ILOS integral) can be reset
    when the path changes while the limiter still smooths the jump in course. Path following is
    planar; see decision 34. Decided by James, 2026-12-14.
25. **Loiter (#14).** A vehicle that can't stop holds by circling. A `Loiter` doesn't steer: a
    path-following law follows its `Orbit`, and the loiter is a `Guidance` law like
    `Sequencer`, reading the position and returning its `LoiterProgress` (time, turns, and
    whether its `LoiterLimit` is reached, latched until reset). Turns are the bearing swept
    about the center in the orbit's direction, net of any swept the other way, and counted only
    outside half the radius: a mission reaches a loiter waypoint at the center, and the bearing
    flips by up to half a turn as the vehicle crosses it on the way out, which must not count.
    Both sums are compensated, so a long loiter in `f32` neither drifts nor stalls. In a
    mission the waypoint's hold time is already a loiter for a time. For turns, the hold time
    becomes a timeout and `Sequencer::end_hold` ends the hold once the loiter is complete; that
    method is generic, for any hold that ends on something the sequencer can't see. Loiter
    radius and direction stay with the caller rather than in `Waypoint`, which knows nothing of
    vehicles (decision 9).
26. **Vehicle simulation (#8, #15).** `orientate-examples` gains a kinematic unicycle: a constant
    speed through the medium and a limited turn rate, integrated exactly for a turn rate and
    drift held over the step. A `HeadingAutopilot` steers its heading, not its course over the
    ground, onto the commanded course, so a crosswind or current makes it crab, as a vehicle
    with a compass but no ground-track feedback does. That is the case ILOS exists for: the
    closed-loop tests show LOS settling off a line by $\Delta w / \sqrt{U^2 - w^2}$ where ILOS
    settles on it. Wind and current are a `Drift`, a velocity uniform in space and given as a
    function of time: `ConstantDrift`, and `GustingDrift` with repeating $1 - \cos$ gusts,
    deterministic so a test repeats. `CrossTrackMetrics` and `WaypointTimes` measure path
    following and missions. There are no named vehicle models (decision 24).

27. **A configuration trait (reverses decision 16).** The core is generic over
    `Configuration`, a small trait defined in orientate: `difference` ($q \boxminus q_0$, the
    tangent vector at $q_0$ that leads to $q$), `retract` ($q_0 \boxplus \delta$), `is_finite`,
    `origin` (a fixed point, used as filler in fixed-capacity storage), and two provided
    methods: `is_valid` (a representation's constraint, such as unit norm; `true` by default)
    and `interpolate` (overridden so that segments end exactly). Meaning and argument order
    match `estimate`'s `Manifold` (`boxminus`, `boxplus`), so a type can implement both by
    forwarding. Implementations: `SVector<T, N>` and `UnitQuaternion<T>`, perturbed on the right
    so tangents are body-frame rotation vectors. The tangent is always an `SVector`: `Tangent`
    is a sealed trait whose operations are private, which keeps the core types at
    `Waypoint<C>`, `Setpoint<C>`, `LinearSegment<C, S>`, `Trajectory<C, CAP>` and
    `Mission<C, CAP>`, with no `DefaultAllocator` bounds (the core has no `Dyn`). There is no
    `distance`: acceptance uses $\lVert q \boxminus q_i \rVert$, and mixed-unit arms still scale
    their axes (decision 15). `SlerpSegment` and `OrientationSetpoint` fold into the generic
    types. `ViaPoints` stays on `SVector` for now: Hermite interpolation on $SO(3)$ needs the
    end velocity transported to the start's tangent space. The leg-plane test is
    $(q \boxminus q_i) \cdot (-(p_i \boxminus q_i)) \ge 0$, both tangents at $q_i$, and an
    overflowing difference falls back to the difference from the geodesic midpoint, a positive
    multiple of it. The trait is meant to move to a shared embedded manifold crate used by both
    orientate and `estimate`, re-exported from `orientate::configuration` so the move is not
    breaking. Breaking for v0.4.0. Decided by James, 2026-12-15.
28. **Homing laws (#17, #18, #27).** Proportional navigation lives in `vehicle::pronav` over
    `Engagement<T, N>` and returns `AccelerationSetpoint<T, N>`, generic over any dimension
    $N \ge 2$ using vector forms with no 3D cross products. Closing speed is
    $V_c = -v_r \cdot \hat{u}$ and the LOS unit-vector rate is
    $\dot{\hat{u}} = (v_r + V_c \hat{u}) / R$, scaling as $1/R$ rather than $1/R^2$ for
    numerical stability. `TrueProportionalNavigation` commands $N V_c \dot{\hat{u}}$;
    `PureProportionalNavigation` commands
    $N [(\hat{u} \cdot v_P)\dot{\hat{u}} - (\dot{\hat{u}} \cdot v_P)\hat{u}]$ (equal to
    $N \mathbf{\Omega} \times v_P$ in 3D, strictly orthogonal to $v_P$).
    `AugmentedProportionalNavigation` supports both bases via `AugmentationBase::{True, Pure}`
    (defaulting to `True` in `new`), adding $\frac{N}{2} a_{T,\perp}$ projected normal to the
    LOS (`True`) or pursuer velocity (`Pure`, avoiding a $\cos\eta$ singularity).
    `TerminalAngleGuidance` uses closed-form energy-optimal impact-angle control guidance
    (Ryoo, Cho and Tahk, 2005) with $t_{\text{go}} = R / V_c$ and a normalized orthogonal turn
    guard when $\hat{u}_f \cdot \hat{u} < 0$. Zero range, non-closing targets ($V_c \le 0$), and
    zero pursuer speed (for pure laws) return zero acceleration rather than `Err`, keeping
    closed-loop callers running cleanly through intercept. With all placeholders implemented,
    `GuidanceError::NotImplemented` is removed. Decided by James, 2026-12-21.

29. **Dubins paths (#25).** `vehicle::dubins` solves the six canonical Shkel and Lumelsky
    (2001) words in unit-radius coordinates using frame-neutral `Turn` terminology
    (`PositiveStraightPositive` / `PSP`, etc., matching decision 24) with docs mapping to `L`/`R`
    in ENU and NED. `DubinsPath` is fixed-size, `Copy`, and implements `Path<Scalar = T>` by
    projecting onto its three bounded segments (ties breaking to the later segment), so every
    path-following law follows Dubins paths directly without mixing speed into geometry.
    `sample(arc_length)` returns `(Pose2<T>, curvature)`. Decided by James, 2026-12-21.

30. **Formation guidance (#26).** `vehicle::formation` is a single-follower online law
    tracking a virtual-leader offset in the leader's heading frame, with optional leader turn
    rate $\omega_L$ contributing rigid-body tangential velocity and centripetal acceleration
    feedforward; multi-agent topology and communications stay with the caller. Two laws share
    this reference: `LeaderFollower` (returning `Setpoint<Vector2<T>>` with optional speed
    limit) and `CourseLeaderFollower` (returning `CourseSetpoint<T>` for constant-speed
    vehicles). Decided by James, 2026-12-21.

31. **Shared manifold crate timing (#53).** *Superseded by decision 33.* Moving `Configuration` into a shared embedded
    manifold crate with `estimate` was deferred to v0.5.0 while `estimate` still carried `Dyn` and
    `std`/`alloc` features. Decided by James, 2026-12-21.
32. **The user guide and its examples (follows `estimate`, #24).** Every implemented law —
    configuration-space, path-following, Dubins, formation, and homing — has a page with its
    theory, a short example and a plot; longer examples get a page each.
    - **Nothing on a page is typed by hand if code can supply it.** Snippets are cut from
      `orientate-examples` with `pymdownx.snippets`, and figures are drawn by the examples themselves
      (`--figure`, `plotters`, SVG) and committed. An example returns an error when a claim its page
      makes is false, so the CI `examples` job checks the pages.
    - **`orientate-examples` has a default `std` feature** for the figures, the metrics and the
      runners. Without it the crate is `no_std`, which lets the firmware use the same guidance code
      as the desktop example. `plotters` and `num-traits` are optional behind `std`; the core's
      dependencies don't change.
    - **The firmware runs under QEMU**, not on a board. CI compares its output in `f32` with the same
      code on the host. That checks the arithmetic and the link, not the timing.
    - **An autopilot is part of the comparison.** `PurePursuit` returns the vehicle's current ground
      course with a turn rate, so a loop that holds a *heading* can't fly it in wind. The patrol
      example shows this, and a test pins it. Decided by James, 2026-12-21.
33. **`Configuration` builds directly on `estimate::manifold` (#53).** Once `estimate` v0.4.0
    removed `Dyn` and became unconditionally `#![no_std]` with zero Cargo features (`estimate`
    #102/#104), the blocker to sharing its manifold layer disappeared. Rather than creating a
    third crate, `orientate` now depends directly on `estimate` and defines
    `Configuration: estimate::manifold::Manifold + Copy + PartialEq + Debug`:
    - `difference` and `retract` are removed in favor of `Manifold::boxminus` and
      `Manifold::boxplus`, and the sealed `Tangent` / `TangentOperations` machinery is replaced
      by `estimate::manifold::Tangent<C>` (`OVector<C::Scalar, C::Dim>`).
    - `Configuration` keeps `orientate`'s safety and fixed-capacity storage hooks: `is_finite`,
      `origin`, `is_valid`, and `interpolate`.
    - Implementations cover `OVector<T, D>` (every `SVector<T, N>`), `estimate::manifold::so2::So2<T>`,
      and `estimate::manifold::so3::So3<T, P>` for both `Right` (body-frame) and `Left`
      (world-frame) perturbations, replacing `orientate`'s standalone `UnitQuaternion` $SO(3)$
      implementation. `ViaPoints` stays on `SVector` until `estimate::manifold` carries tangent-space
      transport Jacobians.
    - Generic structs over `C: Configuration` carry `where DefaultAllocator: Allocator<C::Dim>`
      (inherited from `Manifold`), and types storing `Tangent<C>` implement `Copy` conditionally on
      `Owned<C::Scalar, C::Dim>: Copy` (automatically satisfied for every static `Const<N>`).
    - Because `estimate` does not yet provide a `serde` feature for `So2`/`So3`, `orientate`'s
      `serde` feature applies to any `C: Configuration + Serialize/Deserialize` (`SVector` and user
      types), leaving `So2`/`So3` wire serialization to `estimate`.
    - `estimate` becomes a public dependency of `orientate`, so `estimate` must reach 1.0 before
      `orientate` can. Decided by James, 2026-12-21.
34. **Path following is planar, stated (#63).** Everything in `vehicle::path` is 2-D:
    `Path::project` takes a `Vector2`, `PathState::new` takes a `VehicleState<T, 2>`, and a
    `CourseSetpoint` is a single angle. That is by design, now stated where a new user looks
    (README status, the `vehicle` and `vehicle::path` module docs, `VehicleState`): a signed
    cross-track error and a course exist only in the plane, and horizontal path following is
    planar on most vehicles. The intended pattern for a third axis is to project the position
    and velocity onto the horizontal plane for the path law and command the remaining axis
    separately, interpolating it between a leg's ends at `Line::along_track_fraction` or
    following it with its own segment. `VehicleState<T, N>` stays generic only for the homing
    laws in `pronav`, which work in any $N \ge 2$ dimensions. An $N$-dimensional line with a
    cross-track vector rather than a signed scalar is not built; recorded here so the decision
    is explicit if it is ever wanted. Decided 2026-12-26.

## Public dependencies (#28)

Policy: `nalgebra` (and the `simba` `RealField` trait it brings) and `estimate` (for
`Manifold`, `Tangent`, `So2` and `So3`) are accepted public dependencies; orientate stays 0.x
until every public dependency reaches 1.0, or until a specific 0.x base is pinned and declared
1.0 (James's call, #29). Every other pre-1.0 crate stays private or behind an opt-in feature.
Keep this table current.

| Crate | Version | Public? | Note |
|---|---|---|---|
| `nalgebra` | 0.35 | Yes | Accepted. `SVector`/`OVector`, `DimName`, `DefaultAllocator` and `RealField` in signatures |
| `simba` | 0.10 (via nalgebra) | Yes, through `RealField` | Accepted with nalgebra |
| `estimate` | 0.4 | Yes | Accepted (decision 33). `Manifold`, `Tangent`, `So2` and `So3` in signatures; unconditionally `no_std`, no features |
| `rand_core` | 0.10 (via estimate) | No | Transitive only; unused in `orientate` |
| `num-traits`, `libm` | 0.2 (via nalgebra) | No | Transitive only |
| `heapless` | not used | No | Replaced by in-house storage (decision 12) |
| `serde` | 1.x | Behind `serde` feature | Stable, fine. Validated types deserialize through their constructors (#23) |
| `proptest` | 1.x | Dev only | Not part of the API |
| `regulate` | not used | No | Shared types are duplicated as plain data (#31) |

## Open

Nothing is open.

## Constraints

- `no_std`, allocation-free, panic-free core. Enforced by clippy (`unwrap_used`, `expect_used`,
  `panic`, `indexing_slicing` denied) and a bare-metal CI build.
- Static dispatch only; no `dyn Guidance`.
- Public docs follow one template (summary, `# Arguments`, `# Returns`, `# Errors`, a runnable
  `# Examples`), set out in AGENTS.md and enforced by `cargo xtask doc-lint` in CI.
