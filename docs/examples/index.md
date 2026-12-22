# Examples

Every guidance law has a short example on [its own page](../guidance/index.md). The examples here go further. Each
takes one system from its model to a closed loop, and states what the result should be.

They live in `orientate-examples`, a companion crate in the same repository that is not published. The crate holds
everything orientate leaves out: plants to move, controllers to move them, metrics and plotting.

```bash
git clone https://github.com/jbrodovsky/orientate
cd orientate
cargo run -p orientate-examples --example two_link_arm
```

**Every figure and number comes from that code.** CI runs each example, and an example fails if what its page claims
stops being true. The snippets are cut from the same files.

## Coverage

| Law | [Two-link arm](two-link-arm.md) | [Patrol](patrol.md) | [Attitude](attitude.md) | [Own space](planar-pose.md) | [Firmware](firmware.md) |
|---|:-:|:-:|:-:|:-:|:-:|
| [Trapezoidal scaling](../guidance/time-scaling.md) | ✓ | | ✓ | ✓ | |
| [Minimum jerk](../guidance/time-scaling.md) | ✓ | | | | |
| [Segments](../guidance/segments.md) | ✓ | | ✓ | ✓ | |
| [Via points](../guidance/via-points.md) | ✓ | | | | |
| [Sequencing](../guidance/sequencing.md) | ✓ | ✓ | ✓ | ✓ | ✓ |
| [Line of sight](../guidance/los.md) | | ✓ | | | |
| [Integral line of sight](../guidance/ilos.md) | | ✓ | | | ✓ |
| [Pure pursuit](../guidance/pure-pursuit.md) | | ✓ | | | |
| [Vector field](../guidance/vector-field.md) | | ✓ | | | |
| [Loiter](../guidance/loiter.md), rate limit | | ✓ | | | ✓ |

## The examples

[**Two-link arm**](two-link-arm.md): joint-space moves within joint limits. Trapezoid against minimum jerk, and stopping at
each point against passing through.

[**Vehicle patrol**](patrol.md): a circuit with a loiter, in gusting wind, flown by four laws and two autopilots. One
combination never finishes.

[**Attitude slew on SO(3)**](attitude.md): pointing a rigid body at a list of targets, within body-rate limits.

[**Your own space**](planar-pose.md): a planar pose in about thirty lines, and why a plain vector turns the wrong way.

[**Firmware**](firmware.md): the patrol's guidance on a Cortex-M4F, in `f32`, without an operating system.

Two standalone command-line demos also live in `orientate-examples`: `dubins_mission` (a leader
flying a [Dubins path](../guidance/dubins.md) with a wingman in [formation](../guidance/formation.md))
and `homing_intercept` (comparing [proportional navigation](../guidance/pronav.md) and
[terminal-angle guidance](../guidance/terminal-angle.md)).

Start with the [harness page](harness.md) if you want to write one.

## Notation

| Symbol | Meaning |
|---|---|
| $q$, $\dot q$, $\ddot q$ | configuration, velocity, acceleration; a subscript $d$ means commanded |
| $\boxplus$, $\boxminus$ | step from a configuration, and difference of two ([Configuration spaces](../concepts/configuration.md)) |
| $\Delta t$ | time step |
| $p$, $\chi$, $\psi$ | vehicle position, course over the ground, heading |
| $e$ | [cross-track error](../guidance/paths.md) |
| $U$, $w$ | vehicle speed, drift speed |
