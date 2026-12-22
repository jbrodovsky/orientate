//! Input checks shared by constructors and guidance laws, private to the crate.
//!
//! Each returns [`GuidanceError::NonFinite`] for a NaN or $\pm\infty$ and
//! [`GuidanceError::InvalidParameter`] for a finite value outside its range.

use nalgebra::allocator::Allocator;
use nalgebra::{ComplexField, DefaultAllocator, RealField, SVector};

use crate::GuidanceError;
use crate::configuration::Configuration;

/// Checks that every component of `vector` is finite.
pub(crate) fn finite_vector<T: RealField + Copy, const N: usize>(vector: &SVector<T, N>) -> Result<(), GuidanceError> {
    if vector.iter().all(ComplexField::is_finite) {
        Ok(())
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Checks a configuration: [`GuidanceError::NonFinite`] if any component is not finite, and
/// [`GuidanceError::InvalidParameter`] if it fails [`Configuration::is_valid`].
pub(crate) fn valid_configuration<C: Configuration>(configuration: &C) -> Result<(), GuidanceError>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    if !configuration.is_finite() {
        Err(GuidanceError::NonFinite)
    } else if configuration.is_valid() {
        Ok(())
    } else {
        Err(GuidanceError::InvalidParameter)
    }
}

/// Returns `value` if it is finite.
pub(crate) fn finite<T: RealField + Copy>(value: T) -> Result<T, GuidanceError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(GuidanceError::NonFinite)
    }
}

/// Returns `value` if it is finite and $> 0$.
pub(crate) fn positive<T: RealField + Copy>(value: T) -> Result<T, GuidanceError> {
    if finite(value)? > T::zero() {
        Ok(value)
    } else {
        Err(GuidanceError::InvalidParameter)
    }
}

/// Returns `value` if it is finite and $\ge 0$.
pub(crate) fn non_negative<T: RealField + Copy>(value: T) -> Result<T, GuidanceError> {
    if finite(value)? >= T::zero() {
        Ok(value)
    } else {
        Err(GuidanceError::InvalidParameter)
    }
}

#[cfg(test)]
mod tests {
    use super::{finite, finite_vector, non_negative, positive};
    use crate::GuidanceError;
    use nalgebra::Vector2;

    #[test]
    fn vectors() {
        assert_eq!(finite_vector(&Vector2::new(1.0, -2.0)), Ok(()));
        assert_eq!(
            finite_vector(&Vector2::new(1.0, f64::NAN)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            finite_vector(&Vector2::new(f32::INFINITY, 0.0)),
            Err(GuidanceError::NonFinite)
        );
    }

    #[test]
    fn scalars() {
        assert_eq!(finite(-1.0), Ok(-1.0));
        assert_eq!(finite(f64::NEG_INFINITY), Err(GuidanceError::NonFinite));
        assert_eq!(positive(0.5_f32), Ok(0.5));
        assert_eq!(positive(0.0), Err(GuidanceError::InvalidParameter));
        assert_eq!(positive(f64::NAN), Err(GuidanceError::NonFinite));
        assert_eq!(non_negative(0.0), Ok(0.0));
        assert_eq!(non_negative(-1e-9), Err(GuidanceError::InvalidParameter));
        assert_eq!(non_negative(f64::INFINITY), Err(GuidanceError::NonFinite));
    }
}
