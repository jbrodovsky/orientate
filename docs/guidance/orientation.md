# Orientation segments

## Theory

Orientations don't form a vector space, so "a straight line between two rotations" needs a meaning.
The natural one is the shortest turn: rotate about a single fixed axis, straight to the goal. In
quaternions this is spherical linear interpolation (slerp):

$$
q(t) = q_0 \operatorname{Exp}\!\big(s(t)\, \Delta\big), \qquad
\Delta = \operatorname{Log}(q_0^{-1} q_f) \in \mathbb{R}^3.
$$

$\Delta$ is a rotation vector: its direction is the axis, in the body frame, and its length the angle.
Because the axis is fixed, the body rate is simply

$$
\omega = \dot s\, \Delta, \qquad \dot\omega = \ddot s\, \Delta,
$$

so limits on each body axis work exactly as for [vectors](segments.md).

**The short way round.** The quaternions $q$ and $-q$ are the same rotation. $\operatorname{Log}$
picks the one that gives an angle of at most $\pi$, so the sign you happen to pass in doesn't matter.

**Why not interpolate Euler angles?** The result passes through different orientations, turns through a
larger angle on the way, and depends on the order of the angles. It also breaks down near gimbal lock.

**Assumptions:** rest to rest, and limits on body rates rather than torque. At exactly $180°$ two
turns are equally short, and either may be chosen.

## In orientate

It is the same `LinearSegment`, on `So3<T, Right>` (from `estimate::manifold::so3`, re-exported in
`orientate::configuration`), with the same constructors. Use `So3<T, Left>` if your angular rates
and limits are in the fixed world frame instead of the body frame. In the `Setpoint`:

| Field | Meaning |
|---|---|
| `position` | the orientation (`So3<T, Right>`), body to reference frame |
| `velocity` | the body rate $\omega$, in rad/s, in body axes |
| `acceleration` | the body angular acceleration $\dot\omega$ |

## Example

```bash
cargo run -p orientate-examples --example orientation
```

```rust
--8<-- "orientate-examples/examples/orientation.rs:segment"
```

```text
turn: 142.8 deg in 3.47 s
angle turned through: 142.8 deg along the segment, 162.0 deg interpolating Euler angles
peak body rates: 0.385, 0.837, 0.600 rad/s
largest tracking error: 0.004 deg
```

![Body rates over their limits, and the angle turned through](../examples/figures/orientation.svg)


The z axis has the lowest limit, 0.6 rad/s, and sets the pace. The three rates keep a constant ratio
because the axis is fixed. Interpolating Euler angles turns the body $19°$ further to reach the same
place.

**Next:** [Via points](via-points.md). **In depth:** [attitude slew](../examples/attitude.md).
