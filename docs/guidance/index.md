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

## Choosing one

**Can the system stop, and does it keep to a schedule?** Use a trajectory law.

- One move: a [segment](segments.md). Trapezoidal is fastest within the limits. Minimum jerk takes
  longer and is smoother.
- Several points, stopping at each: a [sequencer](sequencing.md) with one segment per leg, as in the
  [two-link arm](../examples/two-link-arm.md).
- Several points without stopping: [via points](via-points.md).

**Does it have to keep moving, or fight a drift?** Use a path-following law.

- Start with [line of sight](los.md). It has one parameter and predictable behavior.
- If the autopilot holds a *heading* and there is wind or current, use
  [integral line of sight](ilos.md).
- If the path curves, use [pure pursuit](pure-pursuit.md) or a [vector field](vector-field.md).
  Pure pursuit needs an autopilot that holds the ground course.

The [vehicle patrol](../examples/patrol.md) flies one mission with all four, and shows that what the
autopilot holds matters as much as the law.

## Limits today

- Path following is planar. Altitude or depth needs its own loop
  ([#63](https://github.com/jbrodovsky/orientate/issues/63)).
- `Waypoint::speed` is stored, but no law reads it. Your code sets the speed
  ([#60](https://github.com/jbrodovsky/orientate/issues/60)).
- Via points are not checked against speed or acceleration limits
  ([#61](https://github.com/jbrodovsky/orientate/issues/61)).

## Planned

Homing on a moving target is planned for v0.4. The proportional navigation types exist in
`vehicle::pronav` as placeholders, and every update returns `GuidanceError::NotImplemented`:

- pure and true proportional navigation ([#17](https://github.com/jbrodovsky/orientate/issues/17))
- augmented proportional navigation ([#18](https://github.com/jbrodovsky/orientate/issues/18))

Also planned: terminal-angle guidance ([#27](https://github.com/jbrodovsky/orientate/issues/27)),
Dubins paths ([#25](https://github.com/jbrodovsky/orientate/issues/25)) and formation guidance
([#26](https://github.com/jbrodovsky/orientate/issues/26)).
