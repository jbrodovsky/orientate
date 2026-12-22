# Examples

Longer closed-loop programs that put several pieces together. The
[guidance law pages](../laws/index.md) have the shorter, one-law examples.

| Example | What it shows |
|---|---|
| [Survey flight](survey-flight.md) | Sequencer, integral line of sight, rate limiter and loiter in gusting wind. |
| [Robot arm](arm.md) | A trapezoidal joint move tracked on a two-link arm. |
| [Attitude slew](attitude.md) | A rigid body tracking an orientation reference. |
| [Firmware](firmware.md) | A mission on a Cortex-M4F, run under QEMU. |

Everything lives in `orientate-examples`, an unpublished crate in the repository. It holds the
simulated plants, the metrics and the plotting, so none of them reach the core crate's
dependencies. The figures are drawn in Rust; add `-- --figure` to redraw them.
