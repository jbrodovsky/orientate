# Getting started

This guide follows the `main` branch, which is ahead of the latest release and changes some of its
types. Until the next release, use `main` to follow along:

```toml
[dependencies]
orientate = { git = "https://github.com/jbrodovsky/orientate" }
nalgebra = "0.35"
```

`nalgebra` supplies the vectors and quaternions. orientate's API takes nalgebra's types, so the two
versions have to match; it also re-exports the crate as `orientate::nalgebra`.

For the latest release, run `cargo add orientate nalgebra` and read its API on
[docs.rs](https://docs.rs/orientate). Before 1.0 a minor release (0.x) may contain breaking
changes, and the [changelog](https://github.com/jbrodovsky/orientate/blob/main/CHANGELOG.md) marks
them.

## Features

| Flag | Default | Enables |
|---|---|---|
| `std` | on | the platform's float math |
| `serde` | off | `Serialize` and `Deserialize` for waypoints, trajectories, setpoints and missions, with or without `std` |

There is no `alloc` feature, because the crate never allocates. For a microcontroller, turn off the
defaults of both crates. Leaving nalgebra's on brings `std` back, and the build fails.

```toml
[dependencies]
orientate = { git = "https://github.com/jbrodovsky/orientate", default-features = false }
nalgebra = { version = "0.35", default-features = false }
```

The [firmware example](examples/firmware.md) is a complete `no_std` program.

## The shape of a program

Every program has the same three steps: make a plan, pick a guidance law, and call it once per
control period. Here two axes move from rest to rest. CI compiles and tests this code
(`orientate/tests/getting_started.rs`).

```rust
--8<-- "orientate/tests/getting_started.rs:program"
```

Paste it into `src/main.rs`, and `cargo run` prints:

```text
setpoint (0.000, 0.000)
setpoint (0.250, -0.125)
setpoint (0.750, -0.375)
setpoint (1.250, -0.625)
setpoint (1.750, -0.875)
setpoint (2.000, -1.000)
the move takes 2.50 s
the axes end at (1.999, -1.000)
```

What to notice:

- **The state is any vector.** Nothing says whether these are meters or radians.
- **Limits are per axis,** and both axes start and stop together. See
  [Straight-line segments](guidance/segments.md).
- **A setpoint has three parts:** position, velocity and acceleration. The last two are the
  feedforward that lets a controller follow without lagging.
- **Time is explicit.** You pass the time step on every update, and nothing reads a clock.
- **Errors are values.** A NaN or a bad parameter returns a `GuidanceError`, and a failed update
  leaves the law as it was. See [The guidance interface](concepts/interface.md).

## Where next

- [Online guidance](concepts/guidance.md): what guidance does, and where orientate stops.
- [Choosing a law](guidance/index.md#choosing-one).
- [Examples](examples/index.md): an arm, a vehicle, a rotating body, and a space of your own.
- [API reference](https://docs.rs/orientate) on docs.rs.
