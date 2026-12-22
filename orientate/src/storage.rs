//! Fixed-capacity storage: an array plus a length, private to the crate.
//!
//! See docs/design.md, decision 12. Public types expose slices of the filled entries, never this
//! type, so it can be swapped for another backend without a breaking change.

use crate::GuidanceError;

/// Up to `CAP` entries of `E`, stored inline with no heap.
///
/// # Invariant
///
/// `len <= CAP`. Entries at `len..CAP` hold the filler value, or stale entries after
/// [`FixedVec::clear`], and are never exposed: equality and `Debug` see only the filled entries.
#[derive(Clone)]
pub(crate) struct FixedVec<E, const CAP: usize> {
    entries: [E; CAP],
    len: usize,
}

impl<E: Copy, const CAP: usize> Copy for FixedVec<E, CAP> {}

impl<E, const CAP: usize> FixedVec<E, CAP> {
    /// An empty store whose unused slots hold `filler`.
    pub(crate) fn new(filler: E) -> Self
    where
        E: Clone,
    {
        Self {
            entries: core::array::from_fn(|_| filler.clone()),
            len: 0,
        }
    }

    /// Appends `entry`, or returns `CapacityExceeded` and leaves the store unchanged.
    pub(crate) fn push(&mut self, entry: E) -> Result<(), GuidanceError> {
        let slot = self
            .entries
            .get_mut(self.len)
            .ok_or(GuidanceError::CapacityExceeded { capacity: CAP })?;
        *slot = entry;
        self.len = self.len.saturating_add(1);
        Ok(())
    }

    /// The filled entries, in insertion order.
    pub(crate) fn as_slice(&self) -> &[E] {
        self.entries.get(..self.len).unwrap_or(&[])
    }

    /// The most recently pushed entry, if any.
    pub(crate) fn last(&self) -> Option<&E> {
        self.as_slice().last()
    }

    /// Forgets every entry. The filler values left behind are never exposed.
    pub(crate) const fn clear(&mut self) {
        self.len = 0;
    }
}

impl<E: PartialEq, const CAP: usize> PartialEq for FixedVec<E, CAP> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<E: Eq, const CAP: usize> Eq for FixedVec<E, CAP> {}

impl<E: core::fmt::Debug, const CAP: usize> core::fmt::Debug for FixedVec<E, CAP> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_list().entries(self.as_slice()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::FixedVec;
    use crate::GuidanceError;

    #[test]
    fn push_until_full_then_refuse() {
        let mut store = FixedVec::<u8, 2>::new(0);
        assert_eq!(store.as_slice().len(), 0);
        store.push(1).unwrap();
        store.push(2).unwrap();
        assert_eq!(store.push(3), Err(GuidanceError::CapacityExceeded { capacity: 2 }));
        assert_eq!(store.as_slice(), &[1, 2]);
        assert_eq!(store.last(), Some(&2));
    }

    #[test]
    fn zero_capacity_refuses_everything() {
        let mut store = FixedVec::<u8, 0>::new(0);
        assert_eq!(store.push(1), Err(GuidanceError::CapacityExceeded { capacity: 0 }));
        assert_eq!(store.last(), None);
    }

    #[test]
    fn clear_empties() {
        let mut store = FixedVec::<u8, 2>::new(0);
        store.push(7).unwrap();
        store.clear();
        assert_eq!(store.as_slice().len(), 0);
        store.push(8).unwrap();
        assert_eq!(store.as_slice(), &[8]);
    }

    #[test]
    fn hidden_slots_take_no_part_in_equality_or_debug() {
        let mut cleared = FixedVec::<u8, 2>::new(0);
        cleared.push(7).unwrap();
        cleared.clear();
        assert_eq!(cleared, FixedVec::new(0));
        assert_eq!(format!("{cleared:?}"), "[]");
        let mut refilled = FixedVec::<u8, 2>::new(9);
        refilled.push(1).unwrap();
        cleared.push(1).unwrap();
        assert_eq!(cleared, refilled);
        assert_eq!(format!("{refilled:?}"), "[1]");
    }
}
