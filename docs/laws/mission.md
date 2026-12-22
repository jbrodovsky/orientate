# Waypoint sequencing

## Theory

A mission is a list of waypoints. A `Sequencer` keeps track of the current leg and decides when to
move to the next. A waypoint $q_w$ with acceptance radius $r$ is reached when

$$
\lVert q \boxminus q_w \rVert \le r.
$$

A disturbed or fast vehicle can pass beside a small radius and circle back forever. The leg-plane
rule also accepts a waypoint once the vehicle is past the plane through it, normal to the leg from
$q_s$:

$$
(q \boxminus q_w) \cdot (q_s \boxminus q_w) \le 0.
$$

A waypoint can also have a hold time, during which the sequencer stays on it before moving on.

## Example

The plant here is pushed by a disturbance its tracker does not know about, so it settles beside
each target.

```rust
--8<-- "orientate-examples/examples/mission.rs:mission"
```

Each control step, the progress carries the target to steer at:

```rust
--8<-- "orientate-examples/examples/mission.rs:step"
```

```sh
cargo run -p orientate-examples --example mission -- --figure
```

![With the radius rule alone the plant stalls beside the first corner; with the leg plane it completes](../examples/figures/mission_track.svg)
