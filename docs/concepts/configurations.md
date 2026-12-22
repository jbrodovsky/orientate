# Configurations

A *configuration* is everything needed to say where a system is: the joint angles of an arm, a
position, or a body's orientation. Guidance laws need only two operations on it:

$$
\delta = q \boxminus q_0 \qquad \text{(difference)}, \qquad
q = q_0 \boxplus \delta \qquad \text{(retraction)},
$$

where $\delta$ is a vector in the tangent space. The `Configuration` trait provides them.

| Type | $q \boxminus q_0$ | $q_0 \boxplus \delta$ |
|---|---|---|
| `SVector<T, N>` | $q - q_0$ | $q_0 + \delta$ |
| `UnitQuaternion<T>` | $\operatorname{Log}(q_0^{-1} q)$ | $q_0 \operatorname{Exp}(\delta)$ |

For a vector these are plain subtraction and addition, whatever the axes mean. For an
orientation, $\delta$ is a rotation vector in the body frame. A law written with
$\boxplus$ and $\boxminus$ therefore moves a robot arm and slews a spacecraft with the same code.
