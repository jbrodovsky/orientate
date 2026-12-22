# Integral line of sight

## Theory

If the controller holds a *heading* while wind or current pushes the vehicle sideways, plain line
of sight settles with a constant offset. Integral line of sight adds a state $e_i$ that builds up
until the vehicle crabs into the drift:

$$
\chi_d = \chi_p - \arctan\left( \frac{e + \sigma e_i}{\Delta} \right), \qquad
\dot{e}_i = \frac{\Delta \, e}{\Delta^2 + (e + \sigma e_i)^2}.
$$

The denominator slows the integration when the vehicle is far from the path, which limits
windup. $\sigma$ is the integral gain. Reset the law when you switch to a new path.

If your autopilot controls the measured course over ground instead, it already removes the drift
and plain [line of sight](line-of-sight.md) is enough.

## Example

```rust
--8<-- "orientate-examples/examples/ilos.rs:law"
```

```sh
cargo run -p orientate-examples --example ilos -- --figure
```

![In a 3 m/s cross current, LOS keeps an offset and ILOS removes it](../examples/figures/ilos_error.svg)
