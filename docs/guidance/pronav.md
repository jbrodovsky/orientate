# Proportional navigation

## Theory

A pursuer at $(p_P, v_P)$ intercepts a target at $(p_T, v_T)$ by driving the rotation rate of the
line of sight (LOS) to zero. With relative position $r = p_T - p_P$, range $R = \lVert r \rVert$,
unit LOS $\hat u = r / R$ and relative velocity $v_r = v_T - v_P$, the closing speed and LOS
unit-vector rate are

$$
V_c = -v_r \cdot \hat u, \qquad
\dot{\hat u} = \frac{v_r + V_c \hat u}{R}.
$$

Writing the laws in vector form avoids 3D cross products, so the same equations run in 2D, 3D, or
any $N \ge 2$ dimensions:

- **True proportional navigation (TPN)** commands acceleration normal to the line of sight:

$$
a_c = N V_c \dot{\hat u}.
$$

- **Pure proportional navigation (PPN)** commands acceleration normal to the pursuer's velocity
  (equal to $N\,\mathbf{\Omega} \times v_P$ in 3D), keeping the pursuer's speed unchanged:

$$
a_c = N \left[ (\hat u \cdot v_P)\,\dot{\hat u} - (\dot{\hat u} \cdot v_P)\,\hat u \right].
$$

- **Augmented proportional navigation (APN)** adds a feedforward term $\frac{N}{2} a_{T,\perp}$ for
  a maneuvering target with acceleration $a_T$, projected normal to the LOS (`AugmentationBase::True`)
  or normal to $v_P$ (`AugmentationBase::Pure`).

**Choosing $N$.** The navigation constant is typically between 3 and 5 ($N = 3$ is energy-optimal
against a non-maneuvering target; $N = 4$ or $5$ buys margin against target maneuvers and autopilot
lag).

**Intercept and non-closing guard.** When $R = 0$, $V_c \le 0$ (target opening), or the pursuer is
stationary under a pure law, every law returns zero acceleration instead of an error, so a
closed-loop caller passes cleanly through closest approach. Output norm is saturated at $a_{\max}$.

## In orientate

- `Engagement::new(pursuer, target, target_acceleration)`: input state in $\mathbb{R}^N$.
- `AccelerationSetpoint`: output carrying `acceleration: SVector<T, N>`.
- `PureProportionalNavigation::new(navigation_constant, max_acceleration)`
- `TrueProportionalNavigation::new(navigation_constant, max_acceleration)`
- `AugmentedProportionalNavigation::new(navigation_constant, max_acceleration)` (true base) and
  `with_base(..., AugmentationBase::Pure)`.

## Example

```bash
cargo run -p orientate-examples --example pronav
```

```rust
--8<-- "orientate-examples/examples/pronav.rs:laws"
```

```text
non-maneuvering target: PPN miss 0.000 m, TPN miss 0.000 m
law             miss (m)   effort (m^2/s^3)   peak |a_c| (m/s^2)
PPN                0.003             5074.9                250.0
TPN                0.000             3867.0                 34.7
APN(True)          0.000             1508.4                 70.1
APN(Pure)          0.003             2128.2                250.0
```

![Proportional navigation intercept trajectories and commanded acceleration against a maneuvering target](../examples/figures/pronav.svg)

Against a non-maneuvering crossing target, both PPN and TPN achieve zero miss distance. Against a
$15\ \text{m/s}^2$ maneuvering target with a 0.25 s autopilot lag, APN feeds the target acceleration
forward from launch and cuts integrated control effort by more than half compared to unaugmented PN.

**Next:** [Terminal-angle guidance](terminal-angle.md).
