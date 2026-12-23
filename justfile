# Local mirror of .github/workflows/ci.yml. `just ci` runs every CI job; keep the two in sync.
#
# The toolchain comes from rust-toolchain.toml, exactly as in CI, so lints match.

# Same flags as the CI `env:` block: any rustc, clippy or rustdoc warning fails. RUSTDOCFLAGS
# replaces `build.rustdocflags` in .cargo/config.toml, so the KaTeX header is repeated here.
export RUSTFLAGS := "-D warnings"
export RUSTDOCFLAGS := "-D warnings --html-in-header orientate/katex-header.html"

# List recipes.
default:
    @just --list

# Every CI job, in order.
ci: fmt deny clippy test examples coverage rustdoc doc-lint user-guide bare-metal qemu

# rustfmt: check formatting.
fmt:
    cargo fmt --all --check

# Apply formatting (not a CI job; the fix for a failing `fmt`).
fmt-fix:
    cargo fmt --all

# Rules and reasons are in deny.toml. Needs `cargo install cargo-deny`.
# dependencies: no GPL, LGPL or AGPL, crates.io sources only, one copy of the shared crates.
deny:
    cargo deny --locked check bans licenses sources

# Not in `just ci`: the Audit workflow runs it weekly and when dependencies change.
# Security advisories, yanked versions and unmaintained direct dependencies.
audit:
    cargo deny --locked check advisories

# clippy: the full feature matrix.
clippy: clippy-default clippy-no-std clippy-serde clippy-no-std-serde

# clippy (default)
clippy-default:
    cargo clippy --workspace --all-targets

# clippy (no_std)
clippy-no-std:
    cargo clippy --workspace --exclude orientate-examples --all-targets --no-default-features

# clippy (serde)
clippy-serde:
    cargo clippy --workspace --all-targets --features orientate/serde

# clippy (no_std + serde)
clippy-no-std-serde:
    cargo clippy --workspace --exclude orientate-examples --all-targets --no-default-features --features orientate/serde

# examples: run every worked example in orientate-examples to completion.
examples:
    for file in orientate-examples/examples/*.rs; do cargo run -p orientate-examples --example "$(basename "$file" .rs)" || exit 1; done

# test (unit tests, property tests and doctests), without and with every optional feature
test:
    cargo test --workspace
    cargo test --workspace --features orientate/serde

# coverage: unit and property tests of the core, gated at 90% (tarpaulin.toml). Report in
# target/coverage/tarpaulin-report.html. Needs `cargo install cargo-tarpaulin`.
coverage:
    CARGO_PROFILE_TEST_OPT_LEVEL=0 cargo tarpaulin --config tarpaulin.toml

# rustdoc
rustdoc:
    cargo doc --workspace --no-deps --features orientate/serde

# doc comments: every public item follows the template in AGENTS.md ("Doc comments").
doc-lint:
    cargo xtask doc-lint

# user guide (mkdocs), strict build.
user-guide:
    uvx --with-requirements docs/requirements.txt mkdocs build --strict

# Not a CI job. Rebuilds on every change to docs/, mkdocs.yml or the code the pages quote;
# `just serve localhost:8001` picks another address.
#
# Serve the user guide at http://localhost:8000 with live reload.
serve address="localhost:8000":
    uvx --with-requirements docs/requirements.txt mkdocs serve --strict --dev-addr {{address}} --watch orientate --watch orientate-examples

# Redraw every figure of the user guide (not a CI job). Commit what changes.
figures:
    for file in orientate-examples/examples/*.rs; do cargo run -p orientate-examples --example "$(basename "$file" .rs)" -- --figure || exit 1; done

# bare metal (thumbv7em-none-eabihf): any std use in the core, or in serde through it, fails
# to link. Then the patrol firmware: clippy for the target (the workspace clippy only sees its host
# build), build and footprint.
bare-metal:
    cargo build -p orientate --no-default-features --target thumbv7em-none-eabihf
    cargo build -p orientate --no-default-features --features serde --target thumbv7em-none-eabihf
    cargo clippy -p orientate-patrol-firmware --target thumbv7em-none-eabihf
    cargo build --profile firmware -p orientate-patrol-firmware --target thumbv7em-none-eabihf
    size -A target/thumbv7em-none-eabihf/firmware/orientate-patrol-firmware

# The patrol firmware under QEMU (Cortex-M4F, `-icount` so its report counts instructions), compared
# with the same code on the host. Needs `qemu-system-arm`.
qemu:
    cargo build --profile firmware -p orientate-patrol-firmware --target thumbv7em-none-eabihf
    timeout 300 qemu-system-arm -machine mps2-an386 -nographic -semihosting-config enable=on,target=native -icount shift=0 -kernel target/thumbv7em-none-eabihf/firmware/orientate-patrol-firmware > target/patrol-qemu.txt
    cargo run --release -p orientate-patrol-firmware -- --compare target/patrol-qemu.txt
    grep -v '^row ' target/patrol-qemu.txt
