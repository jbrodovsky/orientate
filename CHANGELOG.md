# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a
minor version bump (0.x) may contain breaking changes.

## [Unreleased]

### Added

- The domain-generic core over an $N$-dimensional configuration space (`nalgebra::SVector<T, N>`,
  generic real scalar): the `Guidance` trait, `Setpoint`, `Waypoint` with `WaypointBuilder`,
  and the fixed-capacity `Trajectory` with `TrajectoryPoint`. `nalgebra` is re-exported.
- `time_scaling`: the `TimeScaling` trait and rest-to-rest `MinimumJerk` (fixed duration or
  fastest within rate and acceleration limits) and `Trapezoidal` (with triangle fallback)
  scalings.
- `vehicle` module for path following and homing (planned).
- `orientate-sim`: an N-axis double-integrator plant and tracking metrics.
- Property tests for the safety invariants (finite outputs, capacity, unchanged on error).

- The workspace: the `no_std`, allocation-free core crate `orientate`, the unpublished desktop
  simulator `orientate-sim`, and `xtask`.
- `GuidanceError`, with the unchanged-on-error contract.
- The `std` feature. The core builds for `thumbv7em-none-eabihf`.
- The lint policy, doc-comment standard (`cargo xtask doc-lint`), KaTeX math in rustdoc, CI and
  a `justfile` that mirrors it, all shared with `estimate` and `regulate`.
- The README (thesis, scope, non-goals, design principles and roadmap), `docs/design.md` and the
  MkDocs user guide, rewritten for domain-generic guidance.
- Community files: CONTRIBUTING, CITATION, CODE_OF_CONDUCT, SECURITY, and issue and pull
  request templates.

[Unreleased]: https://github.com/jbrodovsky/orientate/commits/main
