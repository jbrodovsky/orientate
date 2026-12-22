//! The vehicle patrol on a Cortex-M4F: flies the whole mission in `f32` and reports over
//! semihosting.
//!
//! It is the desktop example's scenario and guidance, [`Patrol`] flown with [`IntegralLineOfSight`]
//! and an autopilot that holds the heading, in single precision. The binary prints a `row` line for
//! every simulated second, then the flight time, the size of the guidance and, on the target, its
//! cost per update.
//!
//! Built for `thumbv7em-none-eabihf` it is `no_std` and `no_main`, with cortex-m-rt and
//! semihosting, and runs under `qemu-system-arm -machine mps2-an386`. Built for the host it flies
//! the same mission with std and prints the same rows. `--compare FILE` then checks a target run's
//! output against them, which is what CI does.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

use core::fmt::{self, Write};

use orientate::vehicle::path::IntegralLineOfSight;
use orientate::{GuidanceError, Progress};
use orientate_examples::patrol::{AutopilotHold, Patrol, PatrolGuidance, TIME_STEP};

/// One `row` line every this many steps: once per simulated second.
const ROW_EVERY: u32 = 50;
/// The most steps to fly: 600 s.
const MAX_STEPS: u32 = 30_000;
/// The largest difference allowed between a target run's rows and the host's, relative to the
/// value where it exceeds 1.
#[cfg(not(target_os = "none"))]
const TOLERANCE: f32 = 1e-4;

/// Why a flight stopped early.
#[derive(Debug)]
enum Failure {
    /// The guidance or the vehicle failed at this step.
    Guidance(u32, GuidanceError),
    /// Writing the report failed.
    Output,
    /// The mission was still going after [`MAX_STEPS`].
    Unfinished,
}

impl From<fmt::Error> for Failure {
    fn from(_: fmt::Error) -> Self {
        Self::Output
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Guidance(step, error) => write!(formatter, "step {step}: {error}"),
            Self::Output => formatter.write_str("could not write the report"),
            Self::Unfinished => formatter.write_str("the mission did not complete"),
        }
    }
}

/// A free-running timer, for the cost per update.
trait Clock {
    /// The current timestamp.
    fn now(&mut self) -> u32;
    /// The ticks from `start` to `end`.
    fn ticks(&self, start: u32, end: u32) -> u32;
}

/// What a flight accumulates.
#[derive(Clone, Copy, Debug)]
struct Totals {
    /// Guidance updates run.
    updates: u32,
    /// Clock ticks spent in them, summed in `f64`: exact below $2^{53}$.
    ticks: f64,
}

// --8<-- [start:fly]
/// Flies the mission, writing a `row` line every [`ROW_EVERY`] steps: the step, the phase, then the
/// position, the heading, the commanded course and the cross-track error.
fn fly(out: &mut impl Write, clock: &mut impl Clock) -> Result<Totals, Failure> {
    let law = IntegralLineOfSight::new(30.0_f32, 2.0).map_err(|error| Failure::Guidance(0, error))?;
    let mut patrol = Patrol::new(law, AutopilotHold::Heading).map_err(|error| Failure::Guidance(0, error))?;
    let mut totals = Totals { updates: 0, ticks: 0.0 };
    while !patrol.is_complete() {
        let step = totals.updates;
        if step == MAX_STEPS {
            return Err(Failure::Unfinished);
        }
        let sample = patrol
            .step_timed(|update| {
                // Only the guidance is timed, not the simulated vehicle.
                let start = clock.now();
                let setpoint = update();
                let end = clock.now();
                totals.ticks += f64::from(clock.ticks(start, end));
                setpoint
            })
            .map_err(|error| Failure::Guidance(step, error))?;
        totals.updates = step.saturating_add(1);
        if step.is_multiple_of(ROW_EVERY) {
            let phase = match sample.setpoint.progress {
                Progress::Moving { .. } => "leg",
                Progress::Holding { .. } => "loiter",
                Progress::Complete { .. } => "complete",
                Progress::Aborted { .. } => "aborted",
            };
            writeln!(
                out,
                "row {step} {phase} {} {} {} {} {}",
                sample.position.x,
                sample.position.y,
                sample.heading,
                sample.setpoint.course.course,
                sample.setpoint.cross_track_error
            )?;
        }
    }
    writeln!(
        out,
        "mission complete after {:.1} s, {} guidance updates",
        f64::from(totals.updates) * TIME_STEP,
        totals.updates
    )?;
    writeln!(
        out,
        "guidance state {} bytes",
        core::mem::size_of::<PatrolGuidance<f32, IntegralLineOfSight<f32>>>()
    )?;
    Ok(totals)
}
// --8<-- [end:fly]

/// The bare-metal entry point, timer and output.
#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m::peripheral::SYST;
    use cortex_m::peripheral::syst::SystClkSource;
    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::{Clock, Failure, fly};

    /// The SysTick reload: its counter is 24 bits wide.
    const RELOAD: u32 = 0x00FF_FFFF;
    /// Iterations of the calibration delay loop.
    const CALIBRATION: u32 = 10_000_000;
    /// Instructions in one iteration of `cortex_m::asm::delay`: a `subs` and a `bne`.
    const INSTRUCTIONS_PER_ITERATION: f64 = 2.0;

    /// SysTick, counting down from [`RELOAD`] at the core clock.
    struct SysTick;

    impl Clock for SysTick {
        fn now(&mut self) -> u32 {
            SYST::get_current()
        }

        fn ticks(&self, start: u32, end: u32) -> u32 {
            start.wrapping_sub(end) & RELOAD
        }
    }

    #[entry]
    fn main() -> ! {
        let status = match run() {
            Ok(()) => debug::EXIT_SUCCESS,
            Err(failure) => {
                if let Ok(mut out) = hio::hstderr() {
                    let _ = writeln!(out, "error: {failure}");
                }
                debug::EXIT_FAILURE
            }
        };
        debug::exit(status);
        loop {
            cortex_m::asm::wfi();
        }
    }

    // --8<-- [start:target]
    /// Flies the mission, then measures the guidance's cost against a delay loop of known length.
    fn run() -> Result<(), Failure> {
        let mut out = hio::hstdout().map_err(|()| Failure::Output)?;
        let peripherals = cortex_m::Peripherals::take().ok_or(Failure::Output)?;
        let mut systick = peripherals.SYST;
        systick.set_clock_source(SystClkSource::Core);
        systick.set_reload(RELOAD);
        systick.clear_current();
        systick.enable_counter();
        writeln!(
            out,
            "orientate-patrol firmware: mission guidance in f32 on a Cortex-M4F"
        )?;
        let mut clock = SysTick;
        let totals = fly(&mut out, &mut clock)?;
        // `delay(n)` runs n iterations of a two-instruction loop. Under QEMU's `-icount`,
        // SysTick advances in proportion to instructions executed, so the ratio of tick counts
        // is a ratio of instruction counts. On hardware it would be a ratio of cycles to the
        // delay loop's, which is not one instruction per cycle.
        let start = clock.now();
        cortex_m::asm::delay(CALIBRATION);
        let end = clock.now();
        let calibration = f64::from(clock.ticks(start, end));
        let instructions_per_tick = INSTRUCTIONS_PER_ITERATION * f64::from(CALIBRATION) / calibration;
        let per_update = instructions_per_tick * totals.ticks / f64::from(totals.updates);
        writeln!(out, "instructions per guidance update (QEMU -icount): {per_update:.0}")?;
        Ok(())
    }
    // --8<-- [end:target]
}

/// The host build: flies the mission with std and optionally compares a target run's rows.
#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// No timer on the host.
    struct NoClock;

    impl Clock for NoClock {
        fn now(&mut self) -> u32 {
            0
        }

        fn ticks(&self, _start: u32, _end: u32) -> u32 {
            0
        }
    }

    let mut report = String::new();
    fly(&mut report, &mut NoClock).map_err(|failure| failure.to_string())?;
    print!("{report}");
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, path] = arguments.as_slice()
        && flag == "--compare"
    {
        compare(&report, &std::fs::read_to_string(path)?)?;
    } else if !arguments.is_empty() {
        return Err("usage: orientate-patrol-firmware [--compare FILE]".into());
    }
    Ok(())
}

/// A `row` line: the step, the phase, then the numbers.
#[cfg(not(target_os = "none"))]
type Row = (u32, String, Vec<f32>);

/// The `row` lines of a report.
#[cfg(not(target_os = "none"))]
fn rows(report: &str) -> Result<Vec<Row>, Box<dyn std::error::Error>> {
    report
        .lines()
        .filter_map(|line| line.strip_prefix("row "))
        .map(|row| {
            let fields: Vec<&str> = row.split_whitespace().collect();
            match fields.as_slice() {
                [step, phase, values @ ..] if !values.is_empty() => Ok((
                    step.parse()?,
                    (*phase).to_owned(),
                    values.iter().map(|value| value.parse()).collect::<Result<_, _>>()?,
                )),
                _ => Err(format!("malformed row: {row}").into()),
            }
        })
        .collect()
}

/// Fails unless the target's rows match the host's to [`TOLERANCE`], relative to values above 1.
#[cfg(not(target_os = "none"))]
fn compare(host: &str, target: &str) -> Result<(), Box<dyn std::error::Error>> {
    let (host, target) = (rows(host)?, rows(target)?);
    if host.len() != target.len() {
        return Err(format!("{} rows on the host, {} from the target", host.len(), target.len()).into());
    }
    let mut largest = 0.0_f32;
    for ((step, phase, values), (target_step, target_phase, target_values)) in host.iter().zip(&target) {
        if step != target_step || phase != target_phase || values.len() != target_values.len() {
            return Err(
                format!("step {step} ({phase}) on the host, {target_step} ({target_phase}) from the target").into(),
            );
        }
        for (value, target_value) in values.iter().zip(target_values) {
            let difference = (value - target_value).abs() / value.abs().max(1.0);
            if difference.is_nan() || difference > TOLERANCE {
                return Err(format!("step {step}: {value} on the host, {target_value} from the target").into());
            }
            largest = largest.max(difference);
        }
    }
    println!(
        "target matches host on {} rows: largest difference {largest:.1e} (tolerance {TOLERANCE:.0e})",
        host.len(),
    );
    Ok(())
}
