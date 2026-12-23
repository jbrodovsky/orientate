# Formation guidance

## Theory

A follower holds a fixed offset $\delta = (\delta_{\text{along}}, \delta_{\text{across}})$ in the
leader's heading frame, where $\delta_{\text{along}}$ is positive ahead of the leader and
$\delta_{\text{across}}$ is positive toward its positive-turn normal. Rotating $\delta$ by the
leader's heading $\psi_L$ places a **virtual leader** at

$$
\Delta = R(\psi_L)\,\delta, \qquad
p_{\text{ref}} = p_L + \Delta.
$$

When the leader turns at angular rate $\omega_L$, the slot swings as part of a rigid body, adding a
tangential velocity and a centripetal acceleration:

$$
v_{\text{ref}} = v_L + \omega_L \begin{bmatrix} -\Delta_2 \\ \Delta_1 \end{bmatrix}, \qquad
a_{\text{ref}} = -\omega_L^2 \Delta.
$$

Two laws share this reference:

- **Velocity/position control (`LeaderFollower`)** commands the slot position $p_{\text{ref}}$, the
  velocity $v_d = v_{\text{ref}} + k_p (p_{\text{ref}} - p)$ (optionally speed-limited), and the
  centripetal acceleration $a_{\text{ref}}$ as feedforward. Because it controls both speed and
  direction, it holds the full 2D slot through turns.
- **Constant-speed course control (`CourseLeaderFollower`)** projects the follower onto the virtual
  leader's lane normal $\hat n_{\text{ref}} = (-\sin\chi_{\text{ref}}, \cos\chi_{\text{ref}})$ and
  applies [line-of-sight](los.md) steering with the virtual leader's turn rate as feedforward:

$$
\chi_d = \chi_{\text{ref}} - \arctan\!\left(\frac{e}{\Delta_{\text{los}}}\right), \qquad
\dot\chi_d = \omega_{\text{ref}} - \frac{\dot e / \Delta_{\text{los}}}{1 + (e / \Delta_{\text{los}})^2}.
$$

The lane normal turns with the leader, so the error rate has a rotating-frame term:

$$
\dot e = (v - v_{\text{ref}}) \cdot \hat n_{\text{ref}}
  - \omega_{\text{ref}} \, (p - p_{\text{ref}}) \cdot \hat t_{\text{ref}}.
$$

Because a constant-speed vehicle only steers its course, `CourseLeaderFollower` zeroes the
cross-track distance to the slot's lane; along-track spacing during turns requires a separate speed
controller if the outer and inner lanes travel at different arc speeds.

## In orientate

- `FormationOffset::new(along, across)`: desired slot in the leader's heading frame.
- `LeaderState::new(vehicle, heading, turn_rate)`: leader position, velocity, heading and $\omega_L$.
- `FormationState::new(follower, leader)`: input to both laws.
- `LeaderFollower::new(offset, position_gain)` (and `with_max_speed`): returns `Setpoint<Vector2>`.
- `CourseLeaderFollower::new(offset, lookahead)`: returns `CourseSetpoint`.
- Both expose `.reference(&leader)` returning `FormationReference` (position, velocity,
  acceleration, course and turn rate).

## Example

```bash
cargo run -p orientate-examples --example formation
```

```rust
--8<-- "orientate-examples/examples/formation.rs:laws"
```

```rust
--8<-- "orientate-examples/examples/formation.rs:step"
```

```text
law                     metric                  straight (m)      turn (m)
LeaderFollower          2D slot error                  0.000         0.011
CourseLeaderFollower    lane cross-track               0.025         4.119
```

![Leader path and two wingmen tracking left and right formation slots](../examples/figures/formation.svg)

![Formation slot error and lane cross-track error over straight and turning flight](../examples/figures/formation_error.svg)

The leader flies straight for 25 s and then turns left at 0.08 rad/s. `LeaderFollower` on a double
integrator locks onto its left-hand slot to 0.011 m even through the turn. `CourseLeaderFollower`
on a constant-speed unicycle closes a 14 m lateral offset to 0.025 m on the straight leg; in the
turn, its outer slot moves faster than the unicycle's fixed 5 m/s speed, leaving a bounded
cross-track offset until speed is adjusted.

**Next:** [Proportional navigation](pronav.md).
