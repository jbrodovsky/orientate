//! Time-parameterized trajectories in an $N$-dimensional configuration space.
//!
//! A [`Trajectory`] is a fixed-capacity sequence of [`TrajectoryPoint`]s, each a time $t_k$ and
//! a [`Setpoint`] (position, velocity, acceleration), with strictly increasing times. It is the
//! contract with the companion computer for time-indexed motion: plain data, no heap, the
//! capacity `CAP` chosen at compile time.
//!
//! To generate motion rather than store it, use a [`LinearSegment`](crate::LinearSegment); to
//! play a reference back as a guidance law, use a [`Sampler`](crate::Sampler). Sampling a stored
//! trajectory between its points (cubic and quintic via points) is planned for v0.2.
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
//!
//! let mut trajectory = Trajectory::<f64, 2, 8>::new();
//! trajectory.push(TrajectoryPoint::new(0.0, Setpoint::hold(Vector2::zeros())))?;
//! trajectory.push(TrajectoryPoint::new(2.0, Setpoint::hold(Vector2::new(1.0, 1.0))))?;
//! assert_eq!(trajectory.duration(), Some(2.0));
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::RealField;

use crate::storage::FixedVec;
use crate::validate::finite;
use crate::{GuidanceError, Setpoint};

/// One sample of a trajectory: a time and the setpoint at that time.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{Setpoint, TrajectoryPoint};
///
/// let point = TrajectoryPoint::new(0.5, Setpoint::hold(Vector1::new(2.0)));
/// assert_eq!(point.time, 0.5);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct TrajectoryPoint<T: RealField + Copy, const N: usize> {
    /// The time $t_k$ of the sample, in seconds.
    pub time: T,
    /// The setpoint $q_d(t_k)$, $\dot{q}_d(t_k)$, $\ddot{q}_d(t_k)$.
    pub setpoint: Setpoint<T, N>,
}

impl<T: RealField + Copy, const N: usize> TrajectoryPoint<T, N> {
    /// Creates a sample.
    ///
    /// # Arguments
    ///
    /// * `time` - The time $t_k$, in seconds.
    /// * `setpoint` - The setpoint at $t_k$.
    ///
    /// # Returns
    ///
    /// The sample, unchecked; [`Trajectory::push`] checks it.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{Setpoint, TrajectoryPoint};
    ///
    /// let point = TrajectoryPoint::new(1.0_f32, Setpoint::hold(Vector1::new(0.0)));
    /// assert_eq!(point.setpoint.position.x, 0.0);
    /// ```
    pub const fn new(time: T, setpoint: Setpoint<T, N>) -> Self {
        Self { time, setpoint }
    }

    fn zero() -> Self {
        Self::new(T::zero(), Setpoint::hold(nalgebra::SVector::zeros()))
    }
}

/// Up to `CAP` trajectory samples with strictly increasing times, stored inline.
///
/// # Invariant
///
/// Every stored time and setpoint is finite, $t_0 < t_1 < \dots < t_{n-1}$ with
/// $n \le$ `CAP`, and the span $t_{n-1} - t_0$ is finite. With the `serde` feature a trajectory
/// is a sequence of points; deserializing pushes each one through [`Trajectory::push`], so the
/// invariant holds for data read off a link too, and nothing is allocated.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
///
/// let points = [
///     TrajectoryPoint::new(0.0, Setpoint::hold(Vector3::zeros())),
///     TrajectoryPoint::new(1.0, Setpoint::hold(Vector3::new(1.0, 0.0, 0.0))),
/// ];
/// let trajectory = Trajectory::<f64, 3, 16>::from_points(&points)?;
/// assert_eq!(trajectory.len(), 2);
/// assert_eq!(trajectory.points(), &points);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trajectory<T: RealField + Copy, const N: usize, const CAP: usize> {
    points: FixedVec<TrajectoryPoint<T, N>, CAP>,
}

impl<T: RealField + Copy, const N: usize, const CAP: usize> Default for Trajectory<T, N, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RealField + Copy, const N: usize, const CAP: usize> Trajectory<T, N, CAP> {
    /// Creates an empty trajectory.
    ///
    /// # Returns
    ///
    /// A trajectory with no samples and room for `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::Trajectory;
    ///
    /// let trajectory = Trajectory::<f32, 6, 32>::new();
    /// assert!(trajectory.is_empty());
    /// assert_eq!(trajectory.capacity(), 32);
    /// ```
    pub fn new() -> Self {
        Self {
            points: FixedVec::new(TrajectoryPoint::zero()),
        }
    }

    /// Creates a trajectory from a slice of samples.
    ///
    /// # Arguments
    ///
    /// * `points` - The samples, in strictly increasing time order.
    ///
    /// # Returns
    ///
    /// The trajectory holding every sample.
    ///
    /// # Errors
    ///
    /// As [`Trajectory::push`], for the first sample that fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
    ///
    /// let point = TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(1.0)));
    /// let repeated = [point; 3];
    /// assert_eq!(
    ///     Trajectory::<f64, 1, 2>::from_points(&repeated),
    ///     Err(GuidanceError::InvalidParameter), // equal times are not increasing
    /// );
    /// ```
    pub fn from_points(points: &[TrajectoryPoint<T, N>]) -> Result<Self, GuidanceError> {
        let mut trajectory = Self::new();
        for point in points {
            trajectory.push(*point)?;
        }
        Ok(trajectory)
    }

    /// Appends a sample after the last one.
    ///
    /// # Arguments
    ///
    /// * `point` - The sample; its time must be later than the last stored time.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the sample is stored.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if the time or setpoint contains a NaN or $\pm\infty$,
    /// [`GuidanceError::InvalidParameter`] if the time is not later than the last stored time or
    /// is so far after the first that the span $t - t_0$ overflows, and
    /// [`GuidanceError::CapacityExceeded`] if the trajectory already holds `CAP` samples. On
    /// `Err` the trajectory is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
    ///
    /// let mut trajectory = Trajectory::<f64, 1, 1>::new();
    /// trajectory.push(TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(1.0))))?;
    /// assert_eq!(
    ///     trajectory.push(TrajectoryPoint::new(1.0, Setpoint::hold(Vector1::new(2.0)))),
    ///     Err(GuidanceError::CapacityExceeded { capacity: 1 }),
    /// );
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn push(&mut self, point: TrajectoryPoint<T, N>) -> Result<(), GuidanceError> {
        let time = finite(point.time)?;
        if !point.setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        if self.points.last().is_some_and(|last| time <= last.time) {
            return Err(GuidanceError::InvalidParameter);
        }
        let first = self.points.as_slice().first();
        if first.is_some_and(|first| !(time - first.time).is_finite()) {
            return Err(GuidanceError::InvalidParameter);
        }
        self.points.push(point)
    }

    /// The stored samples.
    ///
    /// # Returns
    ///
    /// The samples, in increasing time order.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::Trajectory;
    ///
    /// assert!(Trajectory::<f64, 2, 4>::new().points().is_empty());
    /// ```
    pub fn points(&self) -> &[TrajectoryPoint<T, N>] {
        self.points.as_slice()
    }

    /// The number of stored samples.
    ///
    /// # Returns
    ///
    /// The sample count $n \le$ `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::Trajectory;
    ///
    /// assert_eq!(Trajectory::<f64, 2, 4>::new().len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.points().len()
    }

    /// Checks whether the trajectory has no samples.
    ///
    /// # Returns
    ///
    /// `true` if there are no samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::Trajectory;
    ///
    /// assert!(Trajectory::<f64, 2, 4>::new().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.points().is_empty()
    }

    /// The maximum number of samples.
    ///
    /// # Returns
    ///
    /// `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use orientate::Trajectory;
    ///
    /// assert_eq!(Trajectory::<f64, 2, 4>::new().capacity(), 4);
    /// ```
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// The time span from the first sample to the last.
    ///
    /// # Returns
    ///
    /// $t_{n-1} - t_0$, always finite, or `None` if the trajectory is empty. A single sample
    /// gives zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
    ///
    /// let points = [
    ///     TrajectoryPoint::new(1.0, Setpoint::hold(Vector1::new(0.0))),
    ///     TrajectoryPoint::new(4.0, Setpoint::hold(Vector1::new(1.0))),
    /// ];
    /// assert_eq!(Trajectory::<f64, 1, 2>::from_points(&points)?.duration(), Some(3.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn duration(&self) -> Option<T> {
        let first = self.points().first()?;
        let last = self.points().last()?;
        Some(last.time - first.time)
    }

    /// Removes every sample, keeping the capacity.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
    ///
    /// let mut trajectory = Trajectory::<f64, 1, 2>::new();
    /// trajectory.push(TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(0.0))))?;
    /// trajectory.clear();
    /// assert!(trajectory.is_empty());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn clear(&mut self) {
        self.points.clear();
    }
}

/// Writes the stored points as a sequence.
#[cfg(feature = "serde")]
impl<T, const N: usize, const CAP: usize> serde::Serialize for Trajectory<T, N, CAP>
where
    T: RealField + Copy + serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.points().serialize(serializer)
    }
}

/// Reads a sequence of points, pushing each one so its order and the capacity are checked.
#[cfg(feature = "serde")]
impl<'de, T, const N: usize, const CAP: usize> serde::Deserialize<'de> for Trajectory<T, N, CAP>
where
    T: RealField + Copy + serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_seq(TrajectoryVisitor(core::marker::PhantomData))
    }
}

/// Builds a [`Trajectory`] from a serialized sequence without allocating.
#[cfg(feature = "serde")]
#[derive(Debug)]
struct TrajectoryVisitor<T, const N: usize, const CAP: usize>(core::marker::PhantomData<T>);

#[cfg(feature = "serde")]
impl<'de, T, const N: usize, const CAP: usize> serde::de::Visitor<'de> for TrajectoryVisitor<T, N, CAP>
where
    T: RealField + Copy + serde::Deserialize<'de>,
{
    type Value = Trajectory<T, N, CAP>;

    fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "at most {CAP} trajectory points in strictly increasing time")
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut points: A) -> Result<Self::Value, A::Error> {
        let mut trajectory = Trajectory::new();
        while let Some(point) = points.next_element()? {
            // The index of the point being pushed, so a long upload's error names the bad one.
            let index = trajectory.len();
            trajectory
                .push(point)
                .map_err(|error| serde::de::Error::custom(format_args!("point {index}: {error}")))?;
        }
        Ok(trajectory)
    }
}

#[cfg(test)]
mod tests {
    use super::{Trajectory, TrajectoryPoint};
    use crate::{GuidanceError, Setpoint};
    use nalgebra::Vector2;

    fn sample(time: f64, position: f64) -> TrajectoryPoint<f64, 2> {
        TrajectoryPoint::new(time, Setpoint::hold(Vector2::new(position, 0.0)))
    }

    #[test]
    fn rejections_leave_trajectory_unchanged() {
        let mut trajectory = Trajectory::<f64, 2, 2>::new();
        trajectory.push(sample(1.0, 0.0)).unwrap();
        let before = trajectory;
        let bad = [
            (sample(1.0, 1.0), GuidanceError::InvalidParameter),
            (sample(0.5, 1.0), GuidanceError::InvalidParameter),
            (sample(f64::NAN, 1.0), GuidanceError::NonFinite),
            (sample(2.0, f64::INFINITY), GuidanceError::NonFinite),
        ];
        for (point, expected) in bad {
            assert_eq!(trajectory.push(point), Err(expected));
            assert_eq!(trajectory, before);
        }
        trajectory.push(sample(2.0, 1.0)).unwrap();
        let full = trajectory;
        assert_eq!(
            trajectory.push(sample(3.0, 2.0)),
            Err(GuidanceError::CapacityExceeded { capacity: 2 })
        );
        assert_eq!(trajectory, full);
    }

    #[test]
    fn duration_of_empty_and_single() {
        let mut trajectory = Trajectory::<f64, 2, 2>::default();
        assert_eq!(trajectory.duration(), None);
        trajectory.push(sample(5.0, 0.0)).unwrap();
        assert_eq!(trajectory.duration(), Some(0.0));
        assert_eq!(trajectory.len(), 1);
        assert!(!trajectory.is_empty());
    }

    #[test]
    fn from_points_reports_capacity() {
        let points = [sample(0.0, 0.0), sample(1.0, 0.0), sample(2.0, 0.0)];
        assert_eq!(
            Trajectory::<f64, 2, 2>::from_points(&points),
            Err(GuidanceError::CapacityExceeded { capacity: 2 })
        );
        let trajectory = Trajectory::<f64, 2, 3>::from_points(&points).unwrap();
        assert_eq!(trajectory.points(), &points);
    }

    #[test]
    fn clear_then_reuse_from_any_time() {
        let mut trajectory = Trajectory::<f32, 1, 2>::new();
        trajectory
            .push(TrajectoryPoint::new(5.0, Setpoint::hold(nalgebra::Vector1::new(0.0))))
            .unwrap();
        trajectory.clear();
        trajectory
            .push(TrajectoryPoint::new(0.0, Setpoint::hold(nalgebra::Vector1::new(0.0))))
            .unwrap();
        assert_eq!(trajectory.len(), 1);
    }

    #[test]
    fn span_that_overflows_is_rejected() {
        let mut trajectory = Trajectory::<f64, 2, 3>::new();
        trajectory.push(sample(-1e308, 0.0)).unwrap();
        trajectory.push(sample(0.0, 0.0)).unwrap();
        let before = trajectory;
        assert_eq!(
            trajectory.push(sample(1e308, 0.0)),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(trajectory, before);
        assert_eq!(trajectory.duration(), Some(1e308));
    }

    #[test]
    fn cleared_trajectory_equals_a_new_one() {
        let mut trajectory = Trajectory::<f64, 2, 2>::new();
        trajectory.push(sample(5.0, 1.0)).unwrap();
        trajectory.clear();
        assert_eq!(trajectory, Trajectory::new());
        assert!(!format!("{trajectory:?}").contains("5.0"));
    }
}
