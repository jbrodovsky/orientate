# Pure pursuit

## Theory

Pure pursuit chooses a goal point on the path a lookahead distance $L$ from the vehicle and turns
along the circular arc that reaches it. With $\eta$ the angle from the ground velocity to the
goal point and $V$ the ground speed, the arc's turn rate is

$$
\dot{\chi}_d = \frac{2 V \sin \eta}{L}.
$$

The command is mostly this rate: the returned course is the vehicle's present course. When the
goal point is behind, $\eta$ is clamped to $\pm \pi / 2$. When the path is farther away than $L$,
the goal is the closest point on it.

## Example

```rust
--8<-- "orientate-examples/examples/pure_pursuit.rs:law"
```

```sh
cargo run -p orientate-examples --example pure_pursuit -- --figure
```

![Joining an orbit with two lookahead distances](../examples/figures/pursuit_track.svg)
![Cross-track error on the orbit](../examples/figures/pursuit_error.svg)
