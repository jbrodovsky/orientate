# Getting started

orientate 0.x is changing quickly, and this guide describes `main`. To use what it describes:

```toml
[dependencies]
orientate = { git = "https://github.com/jbrodovsky/orientate" }
nalgebra = "0.35"
```

For the latest tagged release instead, `cargo add orientate nalgebra`; see the
[changelog](https://github.com/jbrodovsky/orientate/blob/main/CHANGELOG.md) for what differs.
`nalgebra` supplies the vector and quaternion types in the API.

On a microcontroller, turn the default features off:

```toml
[dependencies]
orientate = { git = "https://github.com/jbrodovsky/orientate", default-features = false }
nalgebra = { version = "0.35", default-features = false }
```

## A first program

Plan a move, then ask for one setpoint every control step:

```rust
--8<-- "orientate-examples/examples/getting_started.rs:program"
```

```sh
cargo run -p orientate-examples --example getting_started
```

## Where to go next

- [The guidance interface](concepts/interface.md): the traits every law shares.
- [Guidance laws](laws/index.md): the theory behind each one, with a short example and plots.
- [Examples](examples/index.md): longer closed-loop programs, including a firmware build.
