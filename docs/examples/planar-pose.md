# Your own configuration space

A robot that can drive in any direction while turning has a pose: a position and a heading. orientate has no type for that, so
this example adds one, and shows what goes wrong without it.

## The space

$$
q = (p, \psi) \in \mathbb{R}^2 \times SO(2)
$$

The position is a vector. The heading is an angle, and $180°$ and $-180°$ are the same one. The difference has to respect that:

$$
q \boxminus q_0 = \begin{bmatrix} p - p_0 \\ \operatorname{wrap}(\psi - \psi_0) \end{bmatrix}, \qquad
q_0 \boxplus \delta = \big(p_0 + \delta_p,\ \operatorname{wrap}(\psi_0 + \delta_\psi)\big).
$$

## Code

A plain struct, with its heading wrapped when it is created:

```rust
--8<-- "orientate-examples/src/pose.rs:pose"
```

Then the [`Configuration`](../concepts/configuration.md) trait, which is the two equations above:

```rust
--8<-- "orientate-examples/src/pose.rs:configuration"
```

That is all. `Waypoint`, `Mission`, `LinearSegment` and `Sampler` now accept a `PlanarPose`.

!!! tip "Test the round trip"
    If `difference` and `retract` don't undo each other, everything built on them is wrong. Check
    $q_0 \boxplus (q \boxminus q_0) = q$ for values on both sides of the wrap. `pose.rs` has that test.

## The mission

Drive round a rectangle, turning on the way. The headings are $90°$, $170°$, $-170°$ and $-90°$, so the third leg crosses the wrap.

The loop is generic over any space with three axes, so the same function runs both versions:

```rust
--8<-- "orientate-examples/examples/planar_pose.rs:run"
```

```rust
--8<-- "orientate-examples/examples/planar_pose.rs:compare"
```

## Results

```text
                time (s)      net turn (deg)
PlanarPose         17.42               269.8
Vector3            20.51               -90.2
```

![Plan view of the robot's path, with its heading](figures/planar_pose.svg)

![Angle turned through by the pose and by the plain vector](figures/planar_pose_heading.svg)

On the third leg `PlanarPose` turns $20°$ and carries on in the same direction. `Vector3` sees $-170 - 170 = -340$ and unwinds
almost a full turn. It ends in the right place facing the right way, but takes three seconds longer. A robot with a cable
or a camera would care about more than the time.

## When to write one

- **An angle among other coordinates**, as here.
- **A continuous joint** that can turn past $180°$. One with end stops is a plain number, because it can't take the short way.
- **A position and an orientation together**, for a 6-axis pose.

If all your axes are plain numbers, use `SVector` and write nothing.
