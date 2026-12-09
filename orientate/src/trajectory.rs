//! Trajectory generation (v0.1, planned): minimum jerk and trapezoidal velocity profiles.
//!
//! The minimum-jerk profile between rest-to-rest boundary conditions over duration $T$, with
//! $\tau = t / T$:
//!
//! ```math
//! p(t) = p_0 + (p_f - p_0)\left( 10\tau^3 - 15\tau^4 + 6\tau^5 \right)
//! ```
//!
//! The trapezoidal profile accelerates at $a_{\max}$, cruises at $v_{\max}$ and decelerates,
//! falling back to a triangle when the distance is too short to reach $v_{\max}$.
//!
//! Nothing is implemented yet.
