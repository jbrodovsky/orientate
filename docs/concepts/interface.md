# The guidance interface

Guidance turns a plan into setpoints. It sits between a planner, which decides where to go, and a
controller, which drives the actuators to get there.

orientate splits this into two small traits.

| Trait | Question it answers | Implemented by |
|---|---|---|
| `Reference` | What is the setpoint at time $t$? | `LinearSegment`, `ViaPoints` |
| `Guidance` | Given the state now, what is the next setpoint? | `Sampler`, `Sequencer`, every path-following law |

`Guidance::update(state, time_step)` advances the law by one control step. `reset` forgets
whatever it has accumulated, such as a clock or an integral. A `Sampler` turns any `Reference`
into a `Guidance` law by keeping the clock.

A configuration-space law returns a `Setpoint`: a position $q_d$ with velocity $\dot{q}_d$ and
acceleration $\ddot{q}_d$ to feed forward. A path-following law returns a `CourseSetpoint`: a
course $\chi_d$ and course rate $\dot{\chi}_d$.

Every call is checked. A NaN, an infinity or a non-positive time step is returned as a
`GuidanceError`, and nothing panics.
