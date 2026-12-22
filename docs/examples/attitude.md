# Attitude slew on SO(3)

Point a rigid body, such as a satellite or a camera head, at a list of targets. The body-rate limits must hold on every axis,
and it has to stay on each target for five seconds.

## Model

The configuration is the orientation $q \in SO(3)$, stored as a unit quaternion from body to reference frame. The body
rate $\omega$ is measured in body axes:

$$
\dot q = q\, \omega^\wedge, \qquad \dot\omega = \alpha.
$$

The tracker commands the angular acceleration $\alpha$. There is no inertia or torque, which belong to the controller.

| | x | y | z |
|---|---|---|---|
| Rate limit (rad/s) | 0.10 | 0.15 | 0.20 |
| Acceleration limit (rad/s²) | 0.02 | 0.03 | 0.04 |

## Guidance

A mission of orientations, with a hold at each. A waypoint's acceptance radius is an angle here, 0.1°.

```rust
--8<-- "orientate-examples/examples/attitude_slew.rs:mission"
```

`LegFollower` is the same type the [two-link arm](two-link-arm.md) uses. On `So3<f64, Right>` each leg becomes an
[orientation segment](../guidance/orientation.md): a turn about one fixed axis, by the shortest way, as fast as the limits
allow.

```rust
--8<-- "orientate-examples/examples/attitude_slew.rs:loop"
```

## Results

```text
target    turn (deg)   arrived (s)
0               66.5           9.8
1              125.9          29.6
2               52.7          43.1
3              150.1          65.9
peak body rates: 0.074, 0.133, 0.200 rad/s (limits 0.100, 0.150, 0.200)
largest tracking error: 0.0010 deg
```

![Body rates over their limits, and the angle left to the target](figures/attitude_slew.svg)

- **One axis at most sets the pace.** The rates keep a constant ratio through each turn, because the axis is fixed. In the
  second and fourth turns z runs at its limit, and in the third no axis has room to reach one.
- **Short turns are triangles, and long ones trapezoids,** as on [the time scaling page](../guidance/time-scaling.md).
- **The third target is $-150°$ in yaw, from $170°$.** Subtracting those angles gives $-320°$. The body turns $52.7°$
  instead.
