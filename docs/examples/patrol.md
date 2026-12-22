# Vehicle patrol

A vehicle that can't stop flies a rectangular circuit in gusting wind, and circles one corner twice on the way. Four
[path-following laws](../guidance/index.md) fly the same mission, each with two kinds of autopilot.

## Model

The vehicle is a kinematic unicycle at constant airspeed $U = 10$ m/s, pushed by a wind $w(t)$:

$$
\dot p = U \begin{bmatrix} \cos\psi \\ \sin\psi \end{bmatrix} + w(t), \qquad
\dot\psi = r, \quad |r| \le 1 \text{ rad/s}.
$$

The wind is $(1, 2)$ m/s, plus a gust of up to 1.5 m/s that comes and goes every 30 s.

**Two autopilots.** Both turn at $r = \dot\chi_d + k(\chi_d - \text{measured angle})$. They differ in what they measure:

- **Heading**, from a compass. The vehicle points where it is told, and the wind pushes it sideways.
- **Ground course**, from satellite navigation. The vehicle turns until it *moves* where it is told.

## Mission

| Waypoint (m) | On arrival |
|---|---|
| (500, 0) | carry on |
| (500, 300) | circle twice, radius 60 m, for at most 200 s |
| (0, 300) | carry on |
| (0, 0) | end |

```rust
--8<-- "orientate-examples/src/patrol.rs:scenario"
```

## Guidance

Four parts of orientate are wired into one law:

| Part | Job |
|---|---|
| [`Sequencer`](../guidance/sequencing.md) | which leg, and when to move on. It uses the leg plane, since a vehicle can miss a circle |
| any path law | which course to steer along the leg or the circle |
| [`Loiter`](../guidance/loiter.md) | counts the turns, and ends the hold |
| [`CourseRateLimiter`](../guidance/paths.md) | smooths the jump in course at each corner |

The path law is a type parameter, so changing it changes nothing else.

```rust
--8<-- "orientate-examples/src/patrol.rs:update"
```

Two details matter:

- **The path law is reset when the path changes, and the limiter is not.** ILOS must forget the wind it learned on the
  last leg, but the command must not jump.
- **When the mission is over it keeps circling.** The vehicle still can't stop, so "done" has to be a path too.

## Running it

```rust
--8<-- "orientate-examples/examples/patrol.rs:laws"
```

The error is scored on the legs only, from 15 s after each begins, so it measures how well a law holds the line rather
than how it takes the corner.

## Results

```text
autopilot     law             time (s)   RMS error (m)   max error (m)
heading       LOS                254.6            7.68           13.25
heading       ILOS               257.4            2.32            7.65
heading       pure pursuit    never completes
heading       vector field       253.3            8.74           16.56
ground course LOS                254.4            0.52            4.05
ground course ILOS               258.2            2.35            6.82
ground course pure pursuit       263.9            8.33           38.09
ground course vector field       252.9            0.76            5.62
```

![Plan view of the circuit flown with a heading autopilot](figures/patrol.svg)

The plan view shows the three laws that finish with the heading autopilot.

![Cross-track error on the first leg, holding the heading and holding the ground course](figures/patrol_error.svg)

**Holding the heading,** LOS and the vector field are pushed off the line and stay there, as
[the theory predicts](../guidance/los.md#theory). ILOS learns the wind and cuts the error by 70%. It can't follow the gusts
exactly, because they change faster than it learns.

**Holding the ground course,** the autopilot takes care of the wind itself. Plain LOS is now the best of the four. The integral
has nothing useful left to learn, and what it picks up in the corners costs accuracy.

**Pure pursuit** depends on the autopilot completely. It commands a turn about the *current ground course*. A heading
autopilot takes the crab angle for an error, turns to remove it, and never can, so the vehicle wanders off. With the ground
course it completes, though it swings wide after the corners.

**What to take away:** choose the law and the autopilot together. If you can measure the ground course, hold that and use LOS or a
vector field. If you only have a heading, use ILOS.

The [firmware example](firmware.md) runs this guidance on a microcontroller.
