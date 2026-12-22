# Waypoint sequencing

## Theory

A mission is a list of waypoints $q_1, \dots, q_n$. The sequencer keeps track of which one is active,
decides when it has been reached, and moves on. The leg to waypoint $i$ starts at $p_i$, the previous
waypoint, or for the first leg wherever the system was at the first update.

**Acceptance radius.** The waypoint is reached when the system is close enough:

$$
\lVert q \boxminus q_i \rVert \le R_i.
$$

This is right for a system that can stop on the spot. A vehicle that can't may miss the circle, and
then it never counts as reached.

**Leg plane.** The plane through the waypoint, at a right angle to the leg, catches that case. The
waypoint is also reached once the system is past it:

$$
(q \boxminus q_i) \cdot (q_i \boxminus p_i) \ge 0.
$$

**Holds.** A waypoint may ask for a hold time. The clock starts on arrival, and the sequencer stays put
until it runs out.

**Assumptions:** the leg plane doesn't say how far off the system passed, so a vehicle can go by very
wide and still move on. Watch the [cross-track error](paths.md) if that matters.

## In orientate

- `Waypoint::new(configuration, acceptance_radius)`, or `Waypoint::builder(...)` with `hold_time`.
- `Mission<C, CAP>`: up to `CAP` waypoints, stored in place.
- `Sequencer::new(mission, rule)` with `SwitchingRule::AcceptanceRadius` or
  `AcceptanceRadiusOrLegPlane`.

Each update returns a `Progress`, which carries all the next law needs:

| `Progress` | Do |
|---|---|
| `Moving { index, start, waypoint }` | fly the leg from `start` to the waypoint |
| `Holding { index, waypoint, .. }` | stay there, or [loiter](loiter.md) |
| `Complete { .. }` | the mission is over |
| `Aborted { .. }` | `abort` was called |

The sequencer doesn't move anything itself. `end_hold()` ends a hold early, for example when a loiter has
flown its turns.

!!! note "Speed is up to you"
    A waypoint can store a speed, but no law reads it
    ([#60](https://github.com/jbrodovsky/orientate/issues/60)). Read `waypoint.speed()` yourself.

## Example

```bash
cargo run -p orientate-examples --example sequencing
```

```rust
--8<-- "orientate-examples/examples/sequencing.rs:mission"
```

```rust
--8<-- "orientate-examples/examples/sequencing.rs:step"
```

```text
radius: complete = false, waypoints reached at [] s
radius or leg plane: complete = true, waypoints reached at [26.5, 43.9, 81.0, 106.2] s
```

![Plan view of a four-waypoint mission under both switching rules](../examples/figures/sequencing.svg)


A steady current holds the vehicle 5.7 m off each leg, and the acceptance radius is 4 m. With the radius
alone the vehicle passes the first waypoint and flies on along the line. With the leg plane it turns as
soon as it goes by.

**Next:** [Paths and cross-track error](paths.md). **In depth:**
[vehicle patrol](../examples/patrol.md).
