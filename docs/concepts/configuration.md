# Configuration spaces

A configuration $q$ is where the system is: a position, the joint angles of an arm, a planar
heading, or a 3-D orientation. The core works on any space that implements
`estimate::manifold::Manifold`:

$$
q \boxminus q_0 \in \mathbb{R}^n \quad \text{(boxminus)}, \qquad
q_0 \boxplus \delta \in \mathcal{M} \quad \text{(boxplus)}
$$

The first gives the step from one configuration to another, as an ordinary vector. The second takes
a step. They undo each other: $q_0 \boxplus (q \boxminus q_0) = q$.

Everything else is written in terms of them. A straight move is
$q(t) = q_0 \boxplus s(t)\,(q_f \boxminus q_0)$, and a waypoint $q_i$ is reached when
$\lVert q \boxminus q_i \rVert \le R$. Because `Configuration` extends `estimate`'s `Manifold`,
state types estimated with `estimate` pass straight into `orientate`.

## The spaces provided

| Type | Space | $q \boxminus q_0$ | Use |
|---|---|---|---|
| `SVector<T, N>` (`OVector<T, D>`) | $\mathbb{R}^N$ | $q - q_0$ | positions, joint angles |
| `So2<T>` | $SO(2)$ | $\operatorname{Log}(q_0^{-1} q)$ | planar heading |
| `So3<T, Right>` / `So3<T, Left>` | $SO(3)$ | $\operatorname{Log}(q_0^{-1} q)$ / $\operatorname{Log}(q q_0^{-1})$ | 3-D orientation |

**On vectors** the operations are subtraction and addition, and the equations are the textbook ones.

**On planar headings (`So2<T>`)** the difference is a scalar angle in $(-\pi, \pi]$, always the
short way round across $\pm\pi$.

**On 3-D orientations (`So3<T, P>`)** the difference is a rotation vector: its direction is the axis
to turn about, its length the angle, always at most $\pi$. `Right` puts the rotation vector and
angular velocity in the body frame; `Left` puts them in the world frame. The quaternions $q$ and
$-q$ give the same answer because they are the same rotation. See
[Orientation segments](../guidance/orientation.md).

!!! note "Units and frames are yours"
    No type carries a unit or a frame. A `Vector2` might be north and east in meters or two joint
    angles in radians, and the core can't tell. State the meaning in your own types and docs.

    One consequence: a waypoint's acceptance radius is a plain Euclidean norm. If your axes have
    different units, scale them so that one radius makes sense for all of them.

## Your own space

Implement `Manifold` and `Configuration` when none of the provided spaces fits. The usual reason is
combining positions and rotations into a product manifold. A planar pose $(p, \psi)$ looks like a
`Vector3`, but as a plain vector the difference between headings of $170°$ and $-170°$ is $-340°$,
not $20°$.

`Manifold` provides `boxplus` and `boxminus`, and `Configuration` adds `is_finite` and `origin`
(plus `is_valid` when the representation has a constraint). Here is a planar pose composing
`Vector2` and `So2`, from [the example that uses it](../examples/planar-pose.md):

```rust
--8<-- "orientate-examples/src/pose.rs:configuration"
```

Segments, waypoints, missions and samplers then work on it — and so do `estimate`'s filters. The
one exception is [`ViaPoints`](../guidance/via-points.md), which is for `SVector` only.

If your type has a constraint, such as unit length, override `is_valid` too, and the core rejects
values that break it.

**Next:** [The guidance interface](interface.md).
