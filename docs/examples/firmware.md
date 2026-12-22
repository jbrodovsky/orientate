# Firmware (Cortex-M4F)

The [patrol](patrol.md) as a bare-metal program: the same guidance, in `f32`, with no operating system and no heap.

!!! note "On an emulator, not a board"
    CI runs this under QEMU, which emulates the processor. It shows that the code builds, links and gives the right answers on
    the target. It says nothing about timing on real hardware.

## What runs

The binary flies the whole mission in closed loop, the simulated vehicle included, and prints a line for each simulated second.
It uses [ILOS](../guidance/ilos.md) with the heading autopilot.

`PatrolGuidance` is generic over the scalar, so the firmware and the desktop example compile the same source:

```rust
--8<-- "orientate-examples/firmware/src/main.rs:fly"
```

Only the entry point is specific to the target. It starts a timer, flies the mission, and reports through
[semihosting](https://docs.rs/cortex-m-semihosting), which passes text through the emulator:

```rust
--8<-- "orientate-examples/firmware/src/main.rs:target"
```

## Running it

You need `qemu-system-arm` (`sudo apt install qemu-system-arm`) and [just](https://github.com/casey/just).

```bash
just qemu
```

This builds the firmware, runs it under QEMU, then flies the same mission on your computer and compares every line. They must
agree to one part in ten thousand.

To see the output without QEMU, run it on the host:

```bash
cargo run --release -p orientate-patrol-firmware
```

The mission ends with:

```text
mission complete after 257.4 s, 12870 guidance updates
guidance state 384 bytes
```

The desktop example in `f64` also takes 257.4 s.

## Footprint

| | Bytes |
|---|---|
| Flash: the whole program, with the simulated vehicle, float formatting and semihosting | 41,972 |
| RAM: guidance state, with room for 8 waypoints | 384 |
| Heap | 0 |

Measured with the `firmware` profile (`opt-level = "s"`, LTO) by `just bare-metal`. The target run also reports the
instructions per guidance update, in the CI log of the `qemu` job.

## On your own board

1. **Turn off the default features** of `orientate` and `nalgebra`, as in
   [Getting started](../getting-started.md#features).
2. **Set the memory map.** `memory.x` describes the emulated board. An STM32F4, for example, has its flash at
   `0x0800_0000`.
3. **Replace the simulated vehicle** with your state estimate, and send the course setpoint to your autopilot.
4. **Call `update` at a fixed rate** from a timer, and pass the real time step.
5. **Decide what to do on an error.** A failed update leaves the guidance unchanged, so holding the last setpoint for a step
   is safe.

Use a chip with a floating-point unit, or allow for the cost of doing `f32` in software.
