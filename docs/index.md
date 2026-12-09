# orientate

Guidance in Rust, written the way the math is written: waypoints, trajectories and guidance laws
over an $N$-dimensional configuration space, for vehicles and robot arms alike.

Guidance turns a plan into setpoints. The core works on configurations
$q \in \mathbb{R}^N$ (a vehicle position, the joint angles of an arm) and returns a position
with velocity and acceleration feedforward for a controller to track. Vehicle laws, such as
line-of-sight path following and proportional navigation, build on that core and feed
[`regulate`](https://github.com/jbrodovsky/regulate) from a state estimated by
[`estimate`](https://github.com/jbrodovsky/estimate). The core is `no_std`, never allocates and
never panics.

!!! warning "Status: pre-release"
    Not yet published. The contracts (`Guidance`, `Setpoint`, `Waypoint`, `Trajectory`) are in
    place; no guidance law is implemented yet.

## An example law

The minimum-jerk profile between configurations $q_0$ and $q_f$ at rest, over duration $T$ with
$\tau = t / T$, works the same for any $N$:

$$
q(t) = q_0 + (q_f - q_0)\left( 10\tau^3 - 15\tau^4 + 6\tau^5 \right)
$$

## Roadmap

| Milestone | Scope |
|---|---|
| v0.1.0 | Generic core: contracts, design decisions, sim plant, property tests |
| v0.2.0 | N-axis trajectory generation and sampling, waypoint sequencing; first publish |
| v0.3.0 | Vehicle path following: LOS / ILOS, pure pursuit, vector field |
| v0.4.0 | Homing (proportional navigation) and advanced vehicle guidance |

Global planning, inverse kinematics, dynamics and collision checking stay out of scope.
