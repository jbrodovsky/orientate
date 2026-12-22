# Attitude slew

A rigid body starts slightly off its reference and slews to a new orientation.

```sh
cargo run -p orientate-examples --example attitude_slew -- --figure
```

## The plan

```rust
--8<-- "orientate-examples/examples/attitude_slew.rs:plan"
```

## Tracking it

The controller is not part of orientate. This one is a PD law with feedforward:

```rust
--8<-- "orientate-examples/examples/attitude_slew.rs:track"
```

## Results

![Angle remaining to the target](figures/attitude_remaining.svg)
![Tracking error: the initial offset is removed during the slew](figures/attitude_tracking.svg)
