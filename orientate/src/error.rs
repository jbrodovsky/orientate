//! Errors returned by guidance laws.
//!
//! The core never panics; every failure (a non-finite input, an invalid parameter such as a
//! non-positive time step or acceptance radius, a fixed-capacity container that is full) comes
//! back as a [`GuidanceError`].
//!
//! # Invariant
//!
//! A guidance law that returns `Err` leaves its internal state (active waypoint, integrators,
//! clocks) unchanged, so the caller can hold the last setpoint or switch to a fallback, and carry
//! on.
//!
//! # For implementors
//!
//! Compute every intermediate into temporaries and assign to `self` only after the last fallible
//! step. Never write a partial result into the guidance state.
//!
//! # Examples
//!
//! An acceptance radius $R > 0$ decides when a waypoint is reached; a constructor reports a bad
//! radius instead of panicking:
//!
//! ```
//! use orientate::GuidanceError;
//!
//! fn acceptance_radius(radius: f64) -> Result<f64, GuidanceError> {
//!     if radius > 0.0 {
//!         Ok(radius)
//!     } else if radius.is_nan() {
//!         Err(GuidanceError::NonFinite)
//!     } else {
//!         Err(GuidanceError::InvalidParameter)
//!     }
//! }
//!
//! assert_eq!(acceptance_radius(2.0), Ok(2.0));
//! assert_eq!(acceptance_radius(-1.0), Err(GuidanceError::InvalidParameter));
//! assert_eq!(acceptance_radius(f64::NAN), Err(GuidanceError::NonFinite));
//! ```

/// Why a guidance step or constructor failed.
///
/// A guidance law that returns `Err` leaves its state unchanged (see the [module docs](self)).
///
/// The enum is `#[non_exhaustive]`: new failure modes are added by the guidance laws that need
/// them, without a breaking change.
///
/// # Examples
///
/// ```
/// use orientate::GuidanceError;
///
/// let full = GuidanceError::CapacityExceeded { capacity: 32 };
/// assert_eq!(full.to_string(), "capacity of 32 exceeded");
/// assert_eq!(GuidanceError::NonFinite.to_string(), "non-finite value encountered");
/// assert_eq!(GuidanceError::ZeroLength.to_string(), "zero-length move");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GuidanceError {
    /// A NaN or $\pm\infty$ appeared in an input, a parameter or the guidance state.
    NonFinite,
    /// A parameter is outside its valid range.
    ///
    /// For example a non-positive time step, acceptance radius or duration.
    InvalidParameter,
    /// A move of zero length: the start and goal coincide, so there is nothing to move along.
    ///
    /// The caller is already there, which is not a bad parameter: a segment built with per-axis
    /// limits has no fastest duration when no axis moves, and a line through two coincident
    /// points has no direction. Match this variant to hold the goal instead of treating the goal
    /// as a new move; for an orientation, the coincidence is up to sign, since $q$ and $-q$ are
    /// the same rotation (the displacement $q_f \boxminus q_0$ is zero either way).
    ZeroLength,
    /// A fixed-capacity mission or trajectory is full.
    CapacityExceeded {
        /// The number of entries the storage holds.
        capacity: usize,
    },
}

impl core::fmt::Display for GuidanceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFinite => write!(f, "non-finite value encountered"),
            Self::InvalidParameter => write!(f, "parameter is outside its valid range"),
            Self::ZeroLength => write!(f, "zero-length move"),
            Self::CapacityExceeded { capacity } => write!(f, "capacity of {capacity} exceeded"),
        }
    }
}

impl core::error::Error for GuidanceError {}

#[cfg(test)]
mod tests {
    use super::GuidanceError;
    use core::error::Error;

    const ALL: [GuidanceError; 4] = [
        GuidanceError::NonFinite,
        GuidanceError::InvalidParameter,
        GuidanceError::ZeroLength,
        GuidanceError::CapacityExceeded { capacity: 32 },
    ];

    #[test]
    fn display() {
        assert_eq!(GuidanceError::NonFinite.to_string(), "non-finite value encountered");
        assert_eq!(
            GuidanceError::InvalidParameter.to_string(),
            "parameter is outside its valid range"
        );
        assert_eq!(
            GuidanceError::CapacityExceeded { capacity: 32 }.to_string(),
            "capacity of 32 exceeded"
        );
    }

    #[test]
    fn messages_are_distinct() {
        for (i, a) in ALL.iter().enumerate() {
            for b in &ALL[i + 1..] {
                assert_ne!(a.to_string(), b.to_string());
            }
        }
    }

    #[test]
    fn is_an_error_without_source() {
        for e in &ALL {
            let e: &dyn Error = e;
            assert!(e.source().is_none());
        }
    }

    /// Guidance moves errors across threads and into `Box<dyn Error>`; keep it cheap and portable.
    #[test]
    fn is_copy_send_sync_static() {
        const fn assert_bounds<T: Copy + Send + Sync + 'static + Error>() {}
        assert_bounds::<GuidanceError>();
    }
}
