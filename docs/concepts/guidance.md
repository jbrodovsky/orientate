# Online guidance

A system that moves itself usually answers three questions, in this order:

| Question | Part | Runs |
|---|---|---|
| Where am I? | state estimation | every step |
| Where should I be next? | **guidance** | every step |
| What force or torque gets me there? | control | every step |

A planner sits before all three. It chooses a route once, or once in a while, and it may take
seconds. Guidance is what follows the route in real time.

$$
\text{plan} \;\longrightarrow\; \text{guidance} \;\longrightarrow\;
\underbrace{(q_d,\ \dot q_d,\ \ddot q_d)}_{\text{setpoint}} \;\longrightarrow\; \text{controller}
$$

At step $k$ a guidance law reads a state $x_k$ and the time step $\Delta t_k$, and returns a setpoint

$$
s_k = g(x_k, \Delta t_k).
$$

## Two kinds of law

**Trajectory laws** say where to be *at each moment*. They play back a motion that was shaped in
advance to respect speed and acceleration limits. Use them when the system can keep to a schedule
and stop: robot arms, gantries, a satellite turning to a target.

**Path-following laws** say which way to *steer from here*. They have no schedule. They read the
distance from the path and return a course. Use them when something else sets the speed and
stopping is not an option, as for aircraft, boats and ground vehicles in wind or current.

The difference shows under disturbance. If a gust holds a vehicle back, a trajectory keeps running
ahead and the vehicle has to chase it. A path law carries on from wherever the vehicle is.

## Where orientate stops

orientate starts at an uploaded waypoint, trajectory or path, and ends at a setpoint.

- **Planning** (A*, RRT) belongs before it. orientate follows the result, and doesn't check for
  collisions.
- **State estimation** is [estimate](https://jbrodovsky.github.io/estimate/)'s job.
- **Control** is [regulate](https://jbrodovsky.github.io/regulate/)'s job. The examples here use a
  simple PD tracker or heading loop to close the loop.
- **Dynamics and inverse kinematics** belong to your platform. Guidance here is kinematic: you give
  the limits, and the setpoints keep to them.

The three crates share conventions but no types, so each works alone.

**Next:** [Configuration spaces](configuration.md), what $q$ can be.
