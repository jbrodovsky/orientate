# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a
minor version bump (0.x) may contain breaking changes.

## [Unreleased]

### Added

- `GuidanceError::ZeroLength` (#62): a limited segment whose ends coincide, and a `Line` through
  two coincident points, now report "already there" instead of the same `InvalidParameter` as a
  bad limit, so a repeated goal can be told apart from a bad parameter.
- `ViaPoints::peak_velocity`, `ViaPoints::peak_acceleration` and `ViaPoints::with_limits` (#61):
  the exact per-axis peaks of a via-points reference, and a constructor that refuses a trajectory
  exceeding per-axis limits, which is the limited way to retarget from a moving state.
- `Line::along_track_fraction` (#63): the fraction of a leg covered at a position, for
  interpolating a third axis between a leg's ends.

### Changed

- Path following is stated to be planar in the README, the `vehicle` module docs and design
  decision 24 (#63, new decision 34), with the project-the-third-axis pattern documented;
  `VehicleState<T, N>` is noted as generic for the homing laws.
- `Waypoint::speed` is documented as caller-consumed (#60): no law reads it, the `Sequencer`
  passes it through in `Progress::Moving`, and it is a norm along the leg (rad/s along the
  geodesic for an orientation), with a worked example on `Sequencer`.

### Fixed

- `DubinsPath` no longer returns a full circle for identical or near-identical poses (#76).
- `Trapezoidal` and limited segments stay inside their rate limit when the cruise is far longer
  than the ramps (#77).
- `CourseLeaderFollower`'s course rate includes the rotating-frame term (#78).
- `So3::interpolate` no longer flips quaternion sign near a half turn (#79).
- Augmented PN and terminal-angle guidance saturate after summing all terms, and PN laws saturate
  large inputs instead of returning `NonFinite` (#80).
- `MinimumJerk::sample` returns finite accelerations at the shortest accepted durations (#81).
- `DubinsPath` rejects non-finite segments and handles very large and very small problems (#82).
- `Loiter` counts turns on very small orbits (#83).
- Extreme inputs no longer bias or fail `CourseRateLimiter`, `IntegralLineOfSight`, `PurePursuit`,
  `LeaderFollower` or `CourseLeaderFollower` (#84).

## [0.4.1] - 2026-12-22

The first 0.4 release on crates.io. 0.4.0 was tagged but could not be published, because it depended
on `estimate` through git. The API is the same as 0.4.0's.

### Changed

- `estimate` 0.4 comes from crates.io instead of a pinned git commit.
- Releases are published to crates.io by a GitHub Actions workflow (#72).

## [0.4.0] - 2026-12-21

Homing and advanced vehicle guidance, configuration-space unification on
`estimate::manifold::Manifold`, and the complete user guide with runnable examples and bare-metal
Cortex-M4F firmware.

### Documentation

- The user guide has a page for each guidance law (configuration-space, path-following, Dubins
  paths, formation, proportional navigation and terminal-angle guidance), with its theory, a
  runnable example and a plot; pages on concepts and getting started; and longer examples: a
  two-link arm, a vehicle patrol, an attitude slew, a configuration space of your own, and
  firmware. Every snippet and figure comes from code that CI runs (#24, docs/design.md, decision
  32).
- `orientate-examples` gains those examples, a figure writer, shared closed-loop runners, and a
  `no_std` build. `orientate-examples/firmware` flies the patrol on an emulated Cortex-M4F, and CI
  compares it with the host.
- The user guide is wide enough for 120-column code, as on estimate's site.
- Brand pass: a logo, a README banner (light and dark) with badges, and a user guide restyled in
  the crate's accent colour, in a look shared with its companion crates.
- The README and the user guide say which version they describe (`main`, ahead of the latest
  release) instead of claiming a published version, and gain an Install section. The crate-root
  status paragraph no longer says "pre-release". `just serve` previews the user guide (#59).

### Added

- `vehicle::pronav`: `PureProportionalNavigation`, `TrueProportionalNavigation` (#17),
  `AugmentedProportionalNavigation` with `AugmentationBase::{True, Pure}` (#18), and
  `TerminalAngleGuidance` using energy-optimal impact-angle control guidance (Ryoo, Cho and
  Tahk, 2005) (#27), generic over $N \ge 2$ with acceleration saturation and zero-command
  handling for zero range and non-closing targets.
- `vehicle::dubins`: `Pose2`, `DubinsWord` (frame-neutral `Turn` naming with ENU/NED mapping),
  `DubinsSegment` and `DubinsPath` (`shortest`, `with_word`, `sample`), implementing `Path` for
  direct use with all path-following laws (#25).
- `vehicle::formation`: `FormationOffset`, `LeaderState`, `FormationState`,
  `FormationReference`, `LeaderFollower` (position, velocity and centripetal acceleration
  feedforward with optional speed limit) and `CourseLeaderFollower` (lookahead LOS with
  turn-rate feedforward) (#26).
- `serde` support (`deny_unknown_fields`) for `Engagement`, `AccelerationSetpoint`,
  `AugmentationBase`, `Pose2`, `DubinsWord`, `FormationOffset`, `LeaderState` and
  `FormationState`.
- `orientate-examples`: `homing` module (`TargetModel`, `StationaryTarget`,
  `ConstantVelocityTarget`, `ConstantAccelerationTarget`, `WeavingTarget`, `HomingVehicle`
  with optional autopilot lag) and `metrics::MissDistanceMetrics` (#19), plus closed-loop
  tests (`homing`, `formation`, Dubins in `unicycle`) and runnable examples
  (`homing_intercept`, `dubins_mission`).
- docs/design.md decisions 28 to 33 (homing laws, Dubins paths, formation guidance, user guide,
  and building `Configuration` directly on `estimate::manifold::Manifold` for #53).
- `vehicle::wrap_angle` is public. `orientate-examples` wrapped headings with its own copy, which
  used a plain `%` rather than the library's round-to-nearest-turn reduction, so the closed-loop
  checks were not run against the function the guidance laws use. Its copy is gone.
- `Configuration`, the trait the core is now generic over, extending `estimate::manifold::Manifold`
  (`boxminus` $q \boxminus q_0$ and `boxplus` $q_0 \boxplus \delta$) with `is_finite`, `origin`,
  and the provided `is_valid` and `interpolate`. Implemented for `OVector<T, D>` (covering every
  `SVector<T, N>`), `estimate::manifold::so2::So2<T>`, and `estimate::manifold::so3::So3<T, P>`
  (`Right` body-frame and `Left` world-frame perturbations) (docs/design.md, decisions 27 and 33,
  #53).
- `LinearSegment::displacement`, $q_f \boxminus q_0$.
- Property tests for orientation waypoints, segments with body-rate limits down to subnormal
  angles, `So2` segments, `So3<T, Left>` world-frame segments, and a sequencer over orientations.

### Changed

- **Breaking:** `Waypoint<T, N>`, `WaypointBuilder<T, N>`, `Setpoint<T, N>`,
  `TrajectoryPoint<T, N>`, `Trajectory<T, N, CAP>`, `ViaPoints<T, N, CAP>`,
  `LinearSegment<T, N, S>`, `Mission<T, N, CAP>`, `Progress<T, N>` and
  `Sequencer<T, N, CAP>` take a configuration type instead of a scalar and a dimension:
  `Waypoint<C>`, `Setpoint<C>`, `Trajectory<C, CAP>`, `LinearSegment<C, S>`,
  `Mission<C, CAP>` and so on. For vectors write `Waypoint<Vector3<f64>>`; most code infers it.
  `ViaPoints` is implemented for `SVector` only.
- **Breaking:** `SlerpSegment<T, S>` is `LinearSegment<So3<T, Right>, S>` (and `So3<T, Left>` for
  world-frame rates), and `OrientationSetpoint<T>` is `Setpoint<So3<T, Right>>`; its fields
  `orientation`, `angular_velocity` and `angular_acceleration` are now `position`, `velocity` and
  `acceleration`.
- **Breaking:** with the `serde` feature, any configuration that fails `Configuration::is_valid`
  is refused on deserialization rather than silently normalized. `So2` and `So3` come from
  `estimate` (which does not yet provide a `serde` feature).
- **Breaking:** the generic types derive `PartialEq` but no longer `Eq`, which a generic
  configuration can't promise.
- Waypoints, missions and sequencers work on orientations, with acceptance radii in radians.
- docs/design.md: decision 27 reverses decision 16.
- The unpublished `orientate-sim` crate is now `orientate-examples`, matching `estimate-examples`:
  the worked examples and the plants, disturbances and metrics that simulate their data. Import
  paths change from `orientate_sim::` to `orientate_examples::`; the core crate is unaffected.
  CI and `just ci` gain an `examples` job that runs every example.

### Removed

- **Breaking:** `GuidanceError::NotImplemented` (all homing placeholders are now implemented).
- `SlerpSegment` and `OrientationSetpoint` (see Changed).

## [0.3.0] - 2026-12-14

Vehicle path following on plain vectors: LOS, ILOS, pure pursuit and vector field on lines and
orbits, loiter, and a unicycle sim with wind and current drift.

### Added

- `vehicle::VehicleState`, a position and ground velocity in the caller's frame, and
  `vehicle::Turn`.
- `vehicle::path`: the `Path` trait with `Line` and `Orbit`, `PathPoint`, and `PathState` (the
  cross-track error and its rate, the path course and its rate), and the `CourseSetpoint` that
  every vehicle law returns.
- Path-following laws: `LineOfSight` (#7), `IntegralLineOfSight`, which cancels a steady
  crosswind or current (#10), `PurePursuit` (#11), and `VectorField` for lines and orbits (#12,
  #13). `CourseRateLimiter` limits how fast any of them turns.
- `vehicle::path::Loiter`, with `LoiterLimit` and `LoiterProgress`: circling an orbit for a time
  or a number of turns (#14).
- `Sequencer::end_hold`, which ends a hold early, such as when a loiter has done its turns.
- `orientate-sim` (unpublished): `vehicle::Unicycle`, `HeadingAutopilot`, and the `Drift`
  trait with `ConstantDrift` and `GustingDrift` (#8, #15), and `metrics::CrossTrackMetrics` and
  `WaypointTimes` (#8). Closed-loop tests check LOS against its closed-form convergence, ILOS
  against a constant current and gusts, every law on lines and orbits, and a mission with a
  loiter for turns.
- docs/design.md decisions 24 to 26: vehicle laws on plain vectors, loiter, and the vehicle
  simulation.

### Changed

- Vehicle positions are plain `SVector`s in the caller's frame. The typed NED and ENU positions
  planned in decision 10 are dropped, and so are MAVLink mission items and named vehicle models
  (decision 24).

## [0.2.0] - 2026-12-14

N-axis trajectory generation and playback, orientation on $SO(3)$, waypoint sequencing and the
`serde` wire format.

### Added

- `segment::LinearSegment`: straight-line, rest-to-rest moves in $N$ dimensions along any time
  scaling. `minimum_jerk` takes a duration; `minimum_jerk_with_limits` and `trapezoidal` take
  per-axis velocity and acceleration limits and give the fastest move within them, with every
  axis synchronized and the slowest one setting the duration (#21, #22, #36).
- `reference::Reference`, a setpoint as a function of time that holds still at its ends, and
  `Sampler`, the guidance law that plays a reference back with velocity and acceleration
  feedforward (#35).
- `TimeScaling::peak_rate` and `TimeScaling::peak_acceleration`.
- `trajectory::ViaPoints`: samples a `Trajectory` between its points with cubic ($C^1$) or
  quintic ($C^2$) Hermite polynomials, so a `Sampler` plays an uploaded trajectory back (#35,
  #37).
- docs/design.md decisions 16 to 23: concrete spaces with a shared time scaling, per-axis limits,
  references and the sampler, the `serde` wire format (#23), via points, orientation segments,
  and waypoint sequencing.
- The `serde` feature: `Serialize` and `Deserialize` for `Waypoint`, `Trajectory`,
  `TrajectoryPoint`, `Setpoint`, `OrientationSetpoint`, `Mission` and `SwitchingRule`, with or
  without `std`. A `Waypoint` deserializes through its builder, and a `Trajectory` or `Mission`
  (a sequence) through `push`, so data read off a link is checked like data built in code, and
  nothing is allocated. An orientation is normalized as it is read. Unknown fields are rejected,
  so a misspelled optional field can't silently take its default (#23).
- `TryFrom<WaypointBuilder>` for `Waypoint`, the same check as `WaypointBuilder::build`.
- `segment::SlerpSegment`: rest-to-rest rotations on $SO(3)$ along the shortest arc, along any
  time scaling, with per-axis body-rate limits; and `OrientationSetpoint`, an orientation with
  body-frame angular velocity and acceleration feedforward (#38).
- `orientate-sim`: `AttitudeDoubleIntegrator`, a rotational double integrator on $SO(3)$.
- `mission::Mission`, a fixed-capacity list of waypoints, and `Sequencer`, the guidance law that
  walks it leg by leg. A waypoint is reached inside its acceptance radius, or past the plane
  through it normal to the leg (`SwitchingRule`), then held for its hold time. The sequencer's
  setpoint is its explicit `Progress`: moving, holding, complete or aborted (#6).
- `orientate-sim` (unpublished): `arm::TwoLinkArm`, a kinematic planar 2-link arm with forward
  kinematics, and `metrics::AxisLimits` with `LimitMetrics`, which count the samples of a
  reference or a plant that break per-joint limits, and by how far. The `two_link_arm` example
  and closed-loop tests drive the arm with joint-space trajectories (#39).

### Changed

- `TimeScaling` has two new required methods, `peak_rate` and `peak_acceleration`.

## [0.1.0] - 2026-12-12

The generic core: contracts, design decisions, a simulation plant and the safety property tests.
Published to crates.io and tagged on GitHub.

### Added

- The domain-generic core over an $N$-dimensional configuration space (`nalgebra::SVector<T, N>`,
  generic real scalar): the `Guidance` trait, `Setpoint`, `Waypoint` with `WaypointBuilder`,
  and the fixed-capacity `Trajectory` with `TrajectoryPoint`. `nalgebra` is re-exported.
- `GuidanceError`, with the unchanged-on-error contract.
- `time_scaling`, an early part of the 0.2 trajectory generation: the `TimeScaling` trait and
  rest-to-rest `MinimumJerk` (fixed duration or fastest within rate and acceleration limits) and
  `Trapezoidal` (with triangle fallback) scalings. Its API may still change in 0.2.
- Stubs for the planned `mission` (waypoint sequencing) and `vehicle` (path following and
  homing) modules.
- The `std` feature. The core is `no_std` without it and builds for `thumbv7em-none-eabihf`.
- `orientate-sim` (unpublished): an $N$-axis double-integrator plant with per-axis saturation,
  tracking metrics, and a closed-loop harness that runs any configuration-space `Guidance`.
- Property tests for the safety invariants (finite outputs, capacity, unchanged on error), with
  reusable strategies for later guidance laws.
- The workspace: the `no_std`, allocation-free core crate `orientate`, the unpublished desktop
  simulator `orientate-sim`, and `xtask`.
- The lint policy, doc-comment standard (`cargo xtask doc-lint`), KaTeX math in rustdoc, CI and
  a `justfile` that mirrors it, all shared with `estimate` and `regulate`.
- The README (thesis, scope, non-goals, design principles and roadmap), `docs/design.md` and the
  MkDocs user guide, written for domain-generic guidance.
- Community files: CONTRIBUTING, CITATION, CODE_OF_CONDUCT, SECURITY, and issue and pull
  request templates.

[Unreleased]: https://github.com/jbrodovsky/orientate/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/jbrodovsky/orientate/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jbrodovsky/orientate/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jbrodovsky/orientate/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jbrodovsky/orientate/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jbrodovsky/orientate/releases/tag/v0.1.0
