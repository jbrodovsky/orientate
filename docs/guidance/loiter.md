# Loiter

## Theory

A vehicle that can't stop holds position by circling. That takes two parts: a law that flies the circle, and something that
decides when to leave. Any [path-following law](index.md) on an orbit does the first. The loiter does the second, by
time or by turns.

Turns are counted from the bearing $\gamma$ of the vehicle about the center $c$, with $\lambda = \pm 1$ for the direction:

$$
N = \frac{\lambda}{2\pi} \sum_k \operatorname{wrap}(\gamma_k - \gamma_{k-1}).
$$

**Arriving at the center.** A vehicle usually reaches a loiter waypoint by flying through it, and near the center the
bearing swings wildly. So turns only count while the vehicle is at least half the radius out, $d \ge \rho / 2$.
Time counts from the start.

**Assumptions:** the bearing moves less than half a turn between updates, which holds for any sensible time step.

## In orientate

- `Loiter::new(orbit, limit)` with `LoiterLimit::Turns(n)` or `LoiterLimit::Time(seconds)`.
- `update(&position, time_step)` returns the turns and time so far, and whether the loiter is complete.
- `loiter.orbit()` is the path to give the law.

**In a mission,** give the waypoint a hold time so that the [sequencer](sequencing.md) holds there. To leave after a number of
turns instead, call `sequencer.end_hold()` when the loiter completes. The hold time is then the longest it may take.

## Example

```bash
cargo run -p orientate-examples --example loiter
```

```rust
--8<-- "orientate-examples/examples/loiter.rs:loiter"
```

```rust
--8<-- "orientate-examples/examples/loiter.rs:step"
```

```text
complete after 2.0001 turns, 104.1 s
two turns on the orbit alone take 100.5 s
counting starts at 5.3 s
```

![Plan view of a vehicle spiraling out from the center onto its loiter circle](../examples/figures/loiter.svg)

![Turns counted against time](../examples/figures/loiter_turns.svg)


The vehicle starts at the center and spirals out under a [vector field](vector-field.md). Counting starts when it crosses the
dashed red circle, and the loiter completes at two turns.

**Next:** [Dubins paths](dubins.md). **In depth:** [vehicle patrol](../examples/patrol.md).
