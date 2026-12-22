# Firmware

`orientate-examples/firmware` flies a four-corner mission on a Cortex-M4F: a sequencer,
line-of-sight and a course-rate limiter, all in `f32`, with no allocator. The vehicle is
simulated on the chip, and the report goes out over semihosting.

```rust
--8<-- "orientate-examples/firmware/src/main.rs:flight"
```

## Build and run

```sh
cargo build --profile firmware -p orientate-firmware --target thumbv7em-none-eabihf

qemu-system-arm -machine mps2-an386 -nographic \
  -semihosting-config enable=on,target=native \
  -kernel target/thumbv7em-none-eabihf/firmware/orientate-firmware
```

`cargo run -p orientate-firmware` flies the same mission on your computer. Both print:

```text
leg 0 at step 0: cross-track error 0.00 m
leg 1 at step 154: cross-track error 7.60 m
leg 2 at step 290: cross-track error 7.68 m
leg 3 at step 459: cross-track error 7.81 m
mission complete after 595 steps
```

The whole image, with the runtime, the simulated vehicle and the text formatting, is about 33 KB
of flash.

## On real hardware

`memory.x` describes the board QEMU emulates. For another Cortex-M4F, change its two memory
regions, and replace the semihosting output with your serial port and the simulated vehicle with
your position estimate.
