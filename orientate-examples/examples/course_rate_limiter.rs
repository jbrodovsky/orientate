//! A course-rate limiter smoothing the step in a line-of-sight command at a corner.

use core::f64::consts::FRAC_PI_2;

use orientate::Guidance;
use orientate::vehicle::path::{CourseRateLimiter, CourseSetpoint};
use orientate_examples::figure::{self, Color, Figure};

/// The control step, in seconds.
const TIME_STEP: f64 = 0.05;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --8<-- [start:law]
    let mut limiter = CourseRateLimiter::new(0.5)?; // rad/s
    // --8<-- [end:law]
    let mut raw = Vec::new();
    let mut limited = Vec::new();
    for step in 0..160_u32 {
        let time = f64::from(step) * TIME_STEP;
        // The command jumps a quarter turn at 2 s.
        let course = if time < 2.0 { 0.0 } else { FRAC_PI_2 };
        // --8<-- [start:step]
        let setpoint = limiter.update(&CourseSetpoint::new(course, 0.0), TIME_STEP)?;
        // --8<-- [end:step]
        raw.push((time, course));
        limited.push((time, setpoint.course));
    }
    let last = limited.last().map_or(f64::NAN, |point| point.1);
    println!("limited course after 8 s: {last:.3} rad");
    if figure::requested() {
        Figure::new("time (s)", "course (rad)")
            .line("commanded", Color::Grey, raw)
            .line("limited", Color::Blue, limited)
            .save("course_rate_limiter")?;
    }
    Ok(())
}
