# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a
minor version bump (0.x) may contain breaking changes.

## [Unreleased]

### Added

- The workspace: the `no_std`, allocation-free core crate `orientate`, the unpublished desktop
  simulator `orientate-sim`, and `xtask`.
- `GuidanceError`, with the unchanged-on-error contract, and documented placeholder modules for
  the v0.1 roadmap: `waypoint`, `mission`, `path`, `pronav` and `trajectory`.
- The `std` and `libm` features. The core builds for `thumbv7em-none-eabihf`.
- The lint policy, doc-comment standard (`cargo xtask doc-lint`), KaTeX math in rustdoc, CI and
  a `justfile` that mirrors it, all shared with `estimate` and `regulate`.
- The README (thesis, scope, design principles and roadmap), `docs/design.md` and the MkDocs
  user guide.
- Community files: CONTRIBUTING, CITATION, CODE_OF_CONDUCT, SECURITY, and issue and pull
  request templates.

[Unreleased]: https://github.com/jbrodovsky/orientate/commits/main
