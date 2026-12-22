# Guidance laws

Each page gives the theory in brief, the type that implements it, and a runnable example whose plot
comes from that code.

| Law | Reads | Commands | Good for |
|---|---|---|---|
| [Time scaling](time-scaling.md) | time | progress $s(t)$ | the speed profile under every segment |
| [Straight-line segments](segments.md) | time | $q, \dot q, \ddot q$ | one move between two configurations |
| [Orientation segments](orientation.md) | time | orientation, body rates | one turn between two orientations |
| [Via points](via-points.md) | time | $q, \dot q, \ddot q$ | passing through points without stopping |
| [Waypoint sequencing](sequencing.md) | configuration | the active waypoint | walking a list of waypoints |
| [Paths and cross-track error](paths.md) | position, velocity | where the vehicle is on its path | the input to the four laws below |
| [Line of sight](los.md) | path state | course | following lines when drift is small |
| [Integral line of sight](ilos.md) | path state | course | following lines in steady wind or current |
| [Pure pursuit](pure-pursuit.md) | path state | turn rate | curved paths, steering by curvature |
| [Vector field](vector-field.md) | path state | course | lines and orbits, with a set approach angle |
| [Loiter](loiter.md) | position | turns and time flown | holding when you can't stop |
| [Dubins paths](dubins.md) | two poses, turn radius | shortest `Path` | joining poses within a minimum turn radius |
| [Formation guidance](formation.md) | follower and leader | setpoint or course | holding a body-frame slot relative to a leader |
| [Proportional navigation](pronav.md) | `Engagement` | acceleration | intercepting a stationary or maneuvering target |
| [Terminal-angle guidance](terminal-angle.md) | `Engagement` | acceleration | intercepting a target at a chosen approach angle |

## Choosing one

**Can the system stop, and does it keep to a schedule?** Use a trajectory law.

- One move: a [segment](segments.md). Trapezoidal is fastest within the limits. Minimum jerk takes
  longer and is smoother.
- Several points, stopping at each: a [sequencer](sequencing.md) with one segment per leg, as in the
  [two-link arm](../examples/two-link-arm.md).
- Several points without stopping: [via points](via-points.md).

**Does it have to keep moving, or fight a drift?** Use a path-following or formation law.

- Start with [line of sight](los.md). It has one parameter and predictable behavior.
- If the autopilot holds a *heading* and there is wind or current, use
  [integral line of sight](ilos.md).
- If the path curves, use [pure pursuit](pure-pursuit.md) or a [vector field](vector-field.md).
  Pure pursuit needs an autopilot that holds the ground course.
- To connect a start pose to a goal pose with a minimum turn radius, build a
  [Dubins path](dubins.md) and pass it to any of the four path-following laws.
- To hold a slot next to a moving leader, use [formation guidance](formation.md).

The [vehicle patrol](../examples/patrol.md) flies one mission with all four path laws, and shows
that what the autopilot holds matters as much as the law.

**Are you intercepting a target?** Use a homing law.

- For a stationary or steady-velocity target, start with true or pure
  [proportional navigation](pronav.md).
- For a maneuvering target with an estimated acceleration, use augmented proportional navigation
  on the same page.
- To arrive from a chosen direction, use [terminal-angle guidance](terminal-angle.md).

## Limits today

- Path following, Dubins paths and formation guidance are planar. Altitude or depth needs its own
  loop ([#63](https://github.com/jbrodovsky/orientate/issues/63)).
- `Waypoint::speed` is stored, but no law reads it. Your code sets the speed
  ([#60](https://github.com/jbrodovsky/orientate/issues/60)).
- Via points are not checked against speed or acceleration limits
  ([#61](https://github.com/jbrodovsky/orientate/issues/61)).
