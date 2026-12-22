# Guidance laws

Each page gives a short introduction to the theory, a basic example and plots from running it.

## Configuration space

Point-to-point motion for arms, gimbals, positions and orientations.

| Law | What it does |
|---|---|
| [Time scaling](time-scaling.md) | Schedules progress from 0 to 1, smoothly or as fast as limits allow. |
| [Straight-line segments](segments.md) | Moves along the shortest line between two configurations. |
| [Via points](via-points.md) | Passes through a sequence of points with cubic or quintic splines. |
| [Waypoint sequencing](mission.md) | Walks a list of waypoints, switching as each is reached. |

## Path following

Steering a vehicle onto a line or an orbit.

| Law | Course command |
|---|---|
| [Line of sight](line-of-sight.md) | Aim at a point a fixed distance ahead on the path. |
| [Integral line of sight](integral-line-of-sight.md) | The same, with integral action against a drift. |
| [Pure pursuit](pure-pursuit.md) | Fly the arc through a lookahead point. |
| [Vector field](vector-field.md) | Follow a field of courses that bends onto the path. |
| [Loiter](loiter.md) | Count the time or turns spent on an orbit. |
| [Course-rate limiter](course-rate-limiter.md) | Keep any course command within a turn rate. |

## Running the examples

```sh
cargo run -p orientate-examples --example <name>              # print the result
cargo run -p orientate-examples --example <name> -- --figure  # redraw the plots too
```
