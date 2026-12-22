# Configuration spaces

A configuration $q$ is where the system is: a position, the joint angles of an arm, an
orientation. The core works on any space where two operations make sense:

$$
q \boxminus q_0 \in \mathbb{R}^n \quad \text{(difference)}, \qquad
q_0 \boxplus \delta \in \mathcal{M} \quad \text{(retract)}
$$

The first gives the step from one configuration to another, as an ordinary vector. The second takes
a step. They undo each other: $q_0 \boxplus (q \boxminus q_0) = q$.

Everything else is written in terms of them. A straight move is
$q(t) = q_0 \boxplus s(t)\,(q_f \boxminus q_0)$, and a waypoint $q_i$ is reached when
$\lVert q \boxminus q_i \rVert \le R$.

## The spaces provided

| Type | Space | $q \boxminus q_0$ | Use |
|---|---|---|---|
| `SVector<T, N>` | $\mathbb{R}^N$ | $q - q_0$ | positions, joint angles |
| `UnitQuaternion<T>` | $SO(3)$ | $\operatorname{Log}(q_0^{-1} q)$ | orientation |

**On vectors** the operations are subtraction and addition, and the equations are the textbook ones.

**On orientations** the difference is a rotation vector in the body frame: its direction is the axis
to turn about, its length the angle. It is always the short way round, at most $\pi$, and the
quaternions $q$ and $-q$ give the same answer because they are the same rotation. Velocities are
body rates. See [Orientation segments](../guidance/orientation.md).

!!! note "Units and frames are yours"
    No type carries a unit or a frame. A `Vector2` might be north and east in meters or two joint
    angles in radians, and the core can't tell. State the meaning in your own types and docs.

    One consequence: a waypoint's acceptance radius is a plain Euclidean norm. If your axes have
    different units, scale them so that one radius makes sense for all of them.

## Your own space

Implement `Configuration` when neither type fits. The usual reason is an angle among other
coordinates. A planar pose $(p, \psi)$ looks like a `Vector3`, but as a plain vector the difference
between headings of $170°$ and $-170°$ is $-340°$, not $20°$.

Four methods are required: `difference`, `retract`, `is_finite` and `origin`. This is all of it for a
planar pose, from [the example that uses it](../examples/planar-pose.md):

```rust
--8<-- "orientate-examples/src/pose.rs:configuration"
```

Segments, waypoints, missions and samplers then work on it. The one exception is
[`ViaPoints`](../guidance/via-points.md), which is for `SVector` only.

If your type has a constraint, such as unit length, override `is_valid` too, and the core rejects
values that break it.

**Next:** [The guidance interface](interface.md).
