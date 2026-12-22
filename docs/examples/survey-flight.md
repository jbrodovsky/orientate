# Survey flight

A vehicle flies back-and-forth survey lanes in a gusting wind, then loiters.

```sh
cargo run -p orientate-examples --example survey_flight -- --figure
```

## The plan

```rust
--8<-- "orientate-examples/examples/survey_flight.rs:plan"
```

## Each step

The sequencer picks the leg, the steering law follows it, and the limiter smooths the corners.
The integral is reset on every new leg.

```rust
--8<-- "orientate-examples/examples/survey_flight.rs:legs"
```

## The loiter

```rust
--8<-- "orientate-examples/examples/survey_flight.rs:loiter"
```

## Results

![Ground track over the survey lanes and the loiter](figures/survey_track.svg)
![Cross-track error from the current leg; each spike is a leg switch](figures/survey_error.svg)
