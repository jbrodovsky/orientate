# Loiter

## Theory

To loiter is to stay on an orbit for a set time or number of turns. Steering is an ordinary
path-following law on an `Orbit`. `Loiter` only does the bookkeeping: it sums the change in the
bearing $\beta$ from the center, in the orbit's direction $\lambda = \pm 1$,

$$
\text{turns} = \frac{\lambda}{2\pi} \sum_k \operatorname{wrap}(\beta_k - \beta_{k-1}).
$$

Bearings closer to the center than half the radius are ignored, where the bearing swings wildly.

## Example

```rust
--8<-- "orientate-examples/examples/loiter.rs:law"
```

```rust
--8<-- "orientate-examples/examples/loiter.rs:step"
```

```sh
cargo run -p orientate-examples --example loiter -- --figure
```

![Ground track: two turns of the orbit](../examples/figures/loiter_track.svg)
![Turns counted over time](../examples/figures/loiter_turns.svg)
