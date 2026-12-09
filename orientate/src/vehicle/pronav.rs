//! Proportional navigation (v0.1, planned) for intercept and homing.
//!
//! Commands an acceleration proportional to the closing speed $V_c$ and the line-of-sight rate
//! $\dot{\lambda}$, with navigation constant $N$ (typically 3 to 5):
//!
//! ```math
//! a_c = N V_c \dot{\lambda}
//! ```
//!
//! True and pure PN, and augmented PN for a maneuvering target, are planned, all with
//! acceleration limits.
//!
//! Nothing is implemented yet.
