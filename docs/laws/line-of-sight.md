# Line of sight

## Theory

Aim at a point on the path a lookahead distance $\Delta$ ahead of the vehicle's projection. With
path course $\chi_p$ and [cross-track error](../concepts/paths.md) $e$,

$$
\chi_d = \chi_p - \arctan\left( \frac{e}{\Delta} \right).
$$

A short lookahead converges quickly but turns hard and can oscillate. A long one is gentle and
slow. The course-rate feedforward is the time derivative of the same expression.

## Example

```rust
--8<-- "orientate-examples/examples/line_of_sight.rs:law"
```

```sh
cargo run -p orientate-examples --example line_of_sight -- --figure
```

![Ground tracks with three lookahead distances](../examples/figures/los_track.svg)
![Cross-track error with three lookahead distances](../examples/figures/los_error.svg)
