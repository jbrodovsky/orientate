# Terminal-angle guidance

## Theory

Proportional navigation intercepts a target from whatever approach angle the initial geometry
produces. When the pursuer must also arrive along a chosen unit direction $\hat u_f$ — for example,
a vertical dive or a perpendicular approach — **energy-optimal impact-angle control guidance**
(Ryoo, Cho and Tahk, 2005) shapes the trajectory using the time-to-go estimate $t_{\text{go}} = R / V_c$:

$$
a_c = \operatorname{sat}_{a_{\max}}\!\left(
  4 V_c \dot{\hat{u}}
  + \frac{2 \left( v_{T,\perp} - U \hat{u}_{f,\perp} \right)}{t_{\text{go}}}
  + 3 a_{T,\perp}
\right), \qquad t_{\text{go}} = \frac{R}{V_c},
$$

where $U = \lVert v_P \rVert$ is the pursuer's speed and the $\perp$ subscript denotes projection
orthogonal to the unit line of sight $\hat u$. The first term drives the LOS rate to zero like
[true PN](pronav.md) with $N = 4$; the second steers the terminal velocity onto $\hat u_f$; and
the third compensates for target acceleration $a_T$.

**Opposite-approach guard.** When the desired approach is more than $90^\circ$ off the line of
sight ($\hat u_f \cdot \hat u < 0$), $\hat u_{f,\perp}$ is normalized (falling back to a
deterministic orthogonal unit vector when strictly antiparallel) so the turn command stays strong
through large angle offsets. As in [proportional navigation](pronav.md), zero range or a
non-closing target ($V_c \le 0$) returns zero acceleration.

## In orientate

- `TerminalAngleGuidance::new(impact_direction, max_acceleration)`: normalizes the non-zero
  desired terminal approach vector $\hat u_f \in \mathbb{R}^N$ ($N \ge 2$) and validates
  $a_{\max} > 0$.
- Implements `Guidance` over `Engagement<T, N>`, returning `AccelerationSetpoint<T, N>`.
- Works identically in 2D and 3D (or any $N \ge 2$).

## Example

```bash
cargo run -p orientate-examples --example terminal_angle
```

```rust
--8<-- "orientate-examples/examples/terminal_angle.rs:intercept"
```

```text
  target angle    miss (m) angle error (deg)  effort (m^2/s^3)
       -30 deg       0.000              0.00            3687.1
       -60 deg       0.000              0.00            9036.1
       -90 deg       0.000              0.00           10129.6
```

![Terminal-angle intercept arcs and commanded acceleration for -30, -60 and -90 degree impacts](../examples/figures/terminal_angle.svg)

Launched horizontally at 200 m/s toward a stationary target 2000 m downrange, the pursuer lofts
early and dives into the target at $-30^\circ$, $-60^\circ$ or $-90^\circ$ with zero miss distance
and zero impact-angle error. Steeper impact angles require a higher loft and greater integrated
control effort.

**Back to:** [Guidance laws](index.md).
