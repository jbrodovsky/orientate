# The guidance interface

Every law, whatever it reads or commands, implements one trait:

```rust
pub trait Guidance {
    type Scalar: RealField + Copy; // f32 or f64
    type State;                    // what the law reads
    type Setpoint;                 // what it commands

    fn update(&mut self, state: &Self::State, time_step: Self::Scalar)
        -> Result<Self::Setpoint, GuidanceError>;

    fn reset(&mut self);
}
```

| Law | `State` | `Setpoint` |
|---|---|---|
| `Sampler` | `()`: it runs on time alone | `Setpoint<C>`: position, velocity, acceleration |
| `Sequencer` | a configuration `C` | `Progress<C>`: which waypoint, and what to do about it |
| path-following laws | `PathState`: the vehicle relative to its path | `CourseSetpoint`: a course and its rate |
| `CourseRateLimiter` | a `CourseSetpoint` | a `CourseSetpoint` |
| formation laws | `FormationState`: follower and leader states | `Setpoint<Vector2>` (`LeaderFollower`) or `CourseSetpoint` (`CourseLeaderFollower`) |
| homing laws | `Engagement`: pursuer, target, target acceleration | `AccelerationSetpoint`: commanded acceleration in $\mathbb{R}^N$ |

There is no `dyn Guidance`. Write code that takes any law as a generic function, and the compiler
builds one version for each.

## What you can rely on

**Time is an argument.** Pass the time since the last update, in seconds. It need not be constant.
Zero or a negative step is `InvalidParameter`.

**Bad input is an error, not a motion.** A NaN or infinity anywhere in the state returns `NonFinite`.
Library code never panics.

**A failed update changes nothing.** If `update` returns an error, the law is exactly as it was: the
same active waypoint, the same integral, the same timer. The caller can hold the last setpoint and
try again next step.

**`reset` starts over.** It forgets progress but keeps the parameters. Call it when a law with memory
gets a new job. In particular, reset [ILOS](../guidance/ilos.md) when the path changes, because its
integral belongs to the old one.

| `GuidanceError` | Means |
|---|---|
| `NonFinite` | a NaN or infinity in an input, or a result that overflowed |
| `InvalidParameter` | a value outside its range, such as a negative radius |
| `CapacityExceeded` | a fixed-size mission or trajectory is full |

## Combining laws

Laws compose by calling one another, and yours can too. This one, from the examples, turns a
mission into motion. A `Sequencer` picks the leg, a `Sampler` plays it, and the result is itself a
`Guidance`:

```rust
--8<-- "orientate-examples/src/legs.rs:update"
```

It works on a copy and commits at the end, which is a simple way to keep the promise that a failed
update changes nothing. All the core types are `Copy`, so the copy is a plain memory copy.

The same code flies [an arm](../examples/two-link-arm.md), [a rotating body](../examples/attitude.md)
and [a planar robot](../examples/planar-pose.md).

## Fixed capacity

Missions and trajectories store their entries in place, with the size in the type:
`Mission<Vector2<f64>, 8>` has room for eight waypoints. Adding a ninth returns `CapacityExceeded`.
Nothing allocates, so the same types run on a microcontroller.
