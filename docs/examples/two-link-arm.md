# Two-link arm

A planar arm with a shoulder and an elbow moves between joint configurations. The page compares two speed profiles
on one move, then two ways to visit several points.

## Model

The configuration is the pair of joint angles, $q = (\theta_1, \theta_2) \in \mathbb{R}^2$. With link lengths
$\ell_1 = 0.4$ m and $\ell_2 = 0.3$ m, the end effector is at

$$
p(q) = \begin{bmatrix}
\ell_1 \cos\theta_1 + \ell_2 \cos(\theta_1 + \theta_2) \\
\ell_1 \sin\theta_1 + \ell_2 \sin(\theta_1 + \theta_2)
\end{bmatrix}.
$$

Each joint is a double integrator that follows the commanded acceleration. There is no link dynamics, and guidance never
sees $p$: it plans in joint space, and mapping a point in the room to joint angles is your arm's inverse kinematics.

## Limits

The arm has its own limits, and the plan uses lower ones so the tracker has room to correct.

| | Shoulder | Elbow |
|---|---|---|
| Speed: arm / plan (rad/s) | 2.0 / 1.5 | 2.5 / 2.0 |
| Acceleration: arm / plan (rad/s²) | 6.0 / 4.0 | 8.0 / 6.0 |

```rust
--8<-- "orientate-examples/examples/two_link_arm.rs:limits"
```

## One move, two profiles

Both [segments](../guidance/segments.md) are as fast as the planning limits allow:

```rust
--8<-- "orientate-examples/examples/two_link_arm.rs:move"
```

![Shoulder speed and acceleration for the trapezoid and minimum-jerk moves](figures/two_link_arm_move.svg)

The trapezoid takes 1.51 s, and minimum jerk 2.12 s. Both reach the same peak speed. What minimum jerk gives up in time it
returns in smoothness: its acceleration has no steps, and the worst end-effector error falls from 0.115 mm to 0.033 mm.

The joints move in a straight line through joint space, but the hand doesn't. It strays up to 136 mm from the straight
line between its ends. If the hand's path matters, plan more waypoints along it.

## Stopping at each point

A [sequencer](../guidance/sequencing.md) walks the list, and each leg becomes a trapezoidal segment. `LegFollower` joins the
two, and is shown on [the interface page](../concepts/interface.md#combining-laws).

```rust
--8<-- "orientate-examples/examples/two_link_arm.rs:tour"
```

## Passing through

The other way is to treat the stops as [via points](../guidance/via-points.md) and never slow to zero. `ViaPoints` doesn't check
limits, so the example does it. It samples a first guess, finds how far over the limits it goes, and slows the whole
trajectory by exactly that much:

```rust
--8<-- "orientate-examples/examples/two_link_arm.rs:retime"
```

![Shoulder speed and acceleration for the tour, stopping and passing through](figures/two_link_arm_tour.svg)

![The end effector's path through the four points](figures/two_link_arm_path.svg)

## The loop

Every run uses the same one. It checks the reference *and* the arm against the arm's limits.

```rust
--8<-- "orientate-examples/examples/two_link_arm.rs:loop"
```

## Results

```text
                        time (s)  end error (mm)  worst error (mm)  violations
move, trapezoid            1.508          0.0007             0.115           0
move, minimum jerk         2.124          0.0026             0.033           0
tour, stopping             2.603          0.0005             0.236           0
tour, via points           2.665          0.0001             0.122           0
stopping at each with minimum-jerk legs would take 3.080 s
the end effector strays up to 0.136 m from the straight line of the move
```

- **No limit is broken**, by the reference or by the arm.
- **Passing through is not faster than the trapezoids**, though it never stops. The trapezoid spends its time at the
  acceleration limit, while the quintic touches it at one instant. Against legs that are equally smooth, passing through saves
  13%.
- **Choose by what the arm needs.** Trapezoids are simple and quick. Via points keep it moving, without steps in
  acceleration.
