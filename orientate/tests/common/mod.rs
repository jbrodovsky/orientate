//! Shared property-test harness for the safety invariants (#9).
//!
//! Strategies generate finite and adversarial inputs, and [`call_checking_unchanged_on_err`]
//! checks the unchanged-on-error contract every guidance law must keep. Each test file uses
//! `mod common;` and picks what it needs, so later laws reuse the same checks.

use nalgebra::SVector;
use proptest::prelude::*;

/// Finite scalars over a range wide enough to reach large magnitudes without overflow to
/// infinity in a norm.
pub(crate) fn finite_scalar() -> impl Strategy<Value = f64> {
    -1.0e6..1.0e6
}

/// Any scalar, including NaN, $\pm\infty$, zero, subnormals and negatives.
pub(crate) fn any_scalar() -> impl Strategy<Value = f64> {
    prop_oneof![
        4 => finite_scalar(),
        1 => Just(f64::NAN),
        1 => Just(f64::INFINITY),
        1 => Just(f64::NEG_INFINITY),
        1 => Just(0.0),
        1 => Just(f64::MIN_POSITIVE / 2.0),
        1 => proptest::num::f64::ANY,
    ]
}

/// Finite, strictly positive scalars.
pub(crate) fn positive_scalar() -> impl Strategy<Value = f64> {
    1.0e-6..1.0e6
}

/// Configurations with every component finite.
pub(crate) fn finite_vector<const N: usize>() -> impl Strategy<Value = SVector<f64, N>> {
    proptest::array::uniform::<_, N>(finite_scalar()).prop_map(SVector::from)
}

/// Vectors with every component finite and strictly positive, such as per-axis limits.
pub(crate) fn positive_vector<const N: usize>() -> impl Strategy<Value = SVector<f64, N>> {
    proptest::array::uniform::<_, N>(positive_scalar()).prop_map(SVector::from)
}

/// Configurations whose components may be non-finite.
pub(crate) fn any_vector<const N: usize>() -> impl Strategy<Value = SVector<f64, N>> {
    proptest::array::uniform::<_, N>(any_scalar()).prop_map(SVector::from)
}

/// Whether every component of `vector` is finite.
pub(crate) fn is_finite<const N: usize>(vector: &SVector<f64, N>) -> bool {
    vector.iter().all(|component| component.is_finite())
}

/// Runs `operation` on `state` and reports whether the unchanged-on-error contract held.
///
/// # Returns
///
/// The operation's result, and `false` if it returned `Err` but changed `state`. Compares with
/// `Debug` output rather than `PartialEq`, so a NaN already in the state still compares equal to
/// itself.
pub(crate) fn call_checking_unchanged_on_err<S: Clone + core::fmt::Debug, R, E>(
    state: &mut S,
    operation: impl FnOnce(&mut S) -> Result<R, E>,
) -> (Result<R, E>, bool) {
    let before = format!("{state:?}");
    let result = operation(state);
    let contract_held = result.is_ok() || format!("{state:?}") == before;
    (result, contract_held)
}
