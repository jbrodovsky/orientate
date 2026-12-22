# Vector field

## Theory

Assign a desired course to every point in the plane, so that following it leads onto the path.
Far away the vehicle approaches at a fixed angle $\chi_\infty$, and the course bends to the path's
own as the error shrinks:

$$
\chi_d = \chi_p - \chi_\infty \, \frac{2}{\pi} \arctan(k e), \qquad
0 < \chi_\infty \le \frac{\pi}{2}.
$$

The gain $k$ sets how wide the transition is. The same field works on a line and on an orbit,
where the path's curvature supplies the feedforward.

## Example

```rust
--8<-- "orientate-examples/examples/vector_field.rs:law"
```

```sh
cargo run -p orientate-examples --example vector_field -- --figure
```

![Three starts converging onto the line](../examples/figures/vector_field_track.svg)
