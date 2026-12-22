# Course-rate limiter

## Theory

Switching legs makes a course command jump. A vehicle can only turn so fast, so the limiter
bounds the change from the last command to $\dot{\chi}_{\max} \Delta t$, turning the short way:

$$
\chi_k = \chi_{k-1} + \operatorname{sat}_{\dot{\chi}_{\max} \Delta t}
\left( \operatorname{wrap}(\chi_{\text{raw}} - \chi_{k-1}) \right).
$$

It is itself a `Guidance` law whose input is another law's `CourseSetpoint`.

## Example

```rust
--8<-- "orientate-examples/examples/course_rate_limiter.rs:law"
```

```rust
--8<-- "orientate-examples/examples/course_rate_limiter.rs:step"
```

```sh
cargo run -p orientate-examples --example course_rate_limiter -- --figure
```

![A quarter-turn step, limited to 0.5 rad/s](../examples/figures/course_rate_limiter.svg)
