//! Errors returned by guidance laws.
//!
//! The core never panics; every failure (a non-finite position or velocity, an invalid parameter
//! such as a non-positive lookahead distance, a mission with more waypoints than its fixed
//! capacity) comes back as a [`GuidanceError`].
//!
//! # Invariant
//!
//! A guidance law that returns `Err` leaves its internal state (active waypoint, integral of the
//! cross-track error, loiter timer) unchanged, so the caller can hold the last setpoint or switch
//! to a fallback such as loiter or return-to-launch, and carry on.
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
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GuidanceError {
    /// A NaN or ±∞ appeared in a position, velocity, waypoint or the guidance state.
    NonFinite,
    /// A parameter is outside its valid range.
    ///
    /// For example a non-positive lookahead distance, acceptance radius or time step, or a
    /// navigation constant $N \le 0$.
    InvalidParameter,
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
            Self::CapacityExceeded { capacity } => write!(f, "capacity of {capacity} exceeded"),
        }
    }
}

impl core::error::Error for GuidanceError {}

#[cfg(test)]
mod tests {
    use super::GuidanceError;
    use core::error::Error;

    const ALL: [GuidanceError; 3] = [
        GuidanceError::NonFinite,
        GuidanceError::InvalidParameter,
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
