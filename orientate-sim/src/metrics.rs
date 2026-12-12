//! Metrics that closed-loop tests assert on.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate_sim::metrics::TrackingMetrics;
//!
//! let mut metrics = TrackingMetrics::new();
//! metrics.record(&Vector2::new(0.0, 0.0), &Vector2::new(3.0, 4.0))?;
//! assert_eq!(metrics.max_error(), Some(5.0));
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{RealField, SVector};
use orientate::GuidanceError;

/// Running tracking-error statistics: RMS and maximum of $\lVert q_d - q \rVert$.
///
/// ```math
/// e_{\text{rms}} = \sqrt{ \frac{1}{K} \sum_{k=1}^{K} \lVert q_{d,k} - q_k \rVert^2 },
/// \qquad
/// e_{\max} = \max_k \lVert q_{d,k} - q_k \rVert
/// ```
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::GuidanceError;
/// use orientate_sim::metrics::TrackingMetrics;
///
/// let mut metrics = TrackingMetrics::new();
/// metrics.record(&Vector1::new(1.0), &Vector1::new(0.0))?;
/// metrics.record(&Vector1::new(1.0), &Vector1::new(1.0))?;
/// assert_eq!(metrics.samples(), 2);
/// assert_eq!(metrics.rms_error(), Some(0.5_f64.sqrt()));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackingMetrics<T: RealField + Copy> {
    sum_of_squares: T,
    max_error: T,
    samples: u32,
}

impl<T: RealField + Copy> Default for TrackingMetrics<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RealField + Copy> TrackingMetrics<T> {
    /// Creates empty metrics.
    ///
    /// # Returns
    ///
    /// Metrics with no samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_sim::metrics::TrackingMetrics;
    ///
    /// assert_eq!(TrackingMetrics::<f64>::new().rms_error(), None);
    /// ```
    pub fn new() -> Self {
        Self {
            sum_of_squares: T::zero(),
            max_error: T::zero(),
            samples: 0,
        }
    }

    /// Records one sample of the tracking error.
    ///
    /// ```math
    /// e_k = \lVert q_{d,k} - q_k \rVert, \qquad
    /// \textstyle\sum e^2 \leftarrow \sum e^2 + e_k^2, \qquad
    /// e_{\max} \leftarrow \max(e_{\max}, e_k)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `reference` - The reference configuration $q_{d,k}$.
    /// * `actual` - The plant's configuration $q_k$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the sample is recorded.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if either configuration contains a NaN or $\pm\infty$, or if
    /// $e_k$ or the running sum of squares overflows; the metrics are unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_sim::metrics::TrackingMetrics;
    ///
    /// let mut metrics = TrackingMetrics::new();
    /// let result = metrics.record(&Vector1::new(f64::NAN), &Vector1::new(0.0));
    /// assert_eq!(result, Err(GuidanceError::NonFinite));
    /// assert_eq!(metrics.samples(), 0);
    /// ```
    pub fn record<const N: usize>(
        &mut self,
        reference: &SVector<T, N>,
        actual: &SVector<T, N>,
    ) -> Result<(), GuidanceError> {
        let error = (reference - actual).norm();
        let sum_of_squares = self.sum_of_squares + error * error;
        if !sum_of_squares.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        self.sum_of_squares = sum_of_squares;
        self.max_error = self.max_error.max(error);
        self.samples = self.samples.saturating_add(1);
        Ok(())
    }

    /// The number of recorded samples.
    ///
    /// # Returns
    ///
    /// The sample count $K$.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate_sim::metrics::TrackingMetrics;
    ///
    /// assert_eq!(TrackingMetrics::<f32>::new().samples(), 0);
    /// ```
    pub const fn samples(&self) -> u32 {
        self.samples
    }

    /// The root-mean-square tracking error.
    ///
    /// # Returns
    ///
    /// $e_{\text{rms}}$, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_sim::metrics::TrackingMetrics;
    ///
    /// let mut metrics = TrackingMetrics::new();
    /// metrics.record(&Vector1::new(2.0), &Vector1::new(0.0))?;
    /// assert_eq!(metrics.rms_error(), Some(2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn rms_error(&self) -> Option<T> {
        let samples = T::from_u32(self.samples).filter(|count| *count > T::zero())?;
        Some((self.sum_of_squares / samples).sqrt())
    }

    /// The largest tracking error seen.
    ///
    /// # Returns
    ///
    /// $e_{\max}$, or `None` before the first sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::GuidanceError;
    /// use orientate_sim::metrics::TrackingMetrics;
    ///
    /// let mut metrics = TrackingMetrics::new();
    /// metrics.record(&Vector1::new(-3.0), &Vector1::new(0.0))?;
    /// assert_eq!(metrics.max_error(), Some(3.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn max_error(&self) -> Option<T> {
        (self.samples > 0).then_some(self.max_error)
    }
}

#[cfg(test)]
mod tests {
    use super::TrackingMetrics;
    use nalgebra::Vector1;
    use orientate::GuidanceError;

    #[test]
    fn overflow_is_refused_and_leaves_metrics_unchanged() {
        let mut metrics = TrackingMetrics::new();
        // e = 1.5e19, so e^2 = 2.25e38 fits in f32 once but not twice.
        metrics.record(&Vector1::new(1.5e19_f32), &Vector1::new(0.0)).unwrap();
        let before = metrics;
        assert_eq!(
            metrics.record(&Vector1::new(1.5e19), &Vector1::new(0.0)),
            Err(GuidanceError::NonFinite)
        );
        // The difference itself overflows.
        assert_eq!(
            metrics.record(&Vector1::new(3e38), &Vector1::new(-3e38)),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(metrics, before);
        assert_eq!(metrics.max_error(), Some(1.5e19));
    }
}
