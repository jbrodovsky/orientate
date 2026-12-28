//! Time-parameterized trajectories in any [`Configuration`] space.
//!
//! A [`Trajectory`] is a fixed-capacity sequence of [`TrajectoryPoint`]s, each a time $t_k$ and
//! a [`Setpoint`] (position, velocity, acceleration), with strictly increasing times. It is the
//! contract with the companion computer for time-indexed motion: plain data, no heap, the
//! capacity `CAP` chosen at compile time.
//!
//! [`ViaPoints`] samples a trajectory between its points with cubic or quintic Hermite
//! polynomials, so a [`Sampler`](crate::Sampler) can play an uploaded trajectory back as a
//! guidance law. To generate motion rather than store it, use a
//! [`LinearSegment`](crate::LinearSegment).
//!
//! # Examples
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
//!
//! let mut trajectory = Trajectory::<Vector2<f64>, 8>::new();
//! trajectory.push(TrajectoryPoint::new(0.0, Setpoint::hold(Vector2::zeros())))?;
//! trajectory.push(TrajectoryPoint::new(2.0, Setpoint::hold(Vector2::new(1.0, 1.0))))?;
//! assert_eq!(trajectory.duration(), Some(2.0));
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, Owned, RealField, SVector};

use crate::configuration::Configuration;
#[cfg(feature = "serde")]
use crate::configuration::Tangent;
use crate::reference::Reference;
use crate::storage::FixedVec;
use crate::time_scaling::constant;
use crate::validate::{finite, finite_vector, positive};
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
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        deny_unknown_fields,
        bound(
            serialize = "C: serde::Serialize, C::Scalar: serde::Serialize, Tangent<C>: serde::Serialize",
            deserialize = "C: serde::Deserialize<'de>, C::Scalar: serde::Deserialize<'de>, \
                           Tangent<C>: serde::Deserialize<'de>"
        )
    )
)]
pub struct TrajectoryPoint<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    /// The time $t_k$ of the sample, in seconds.
    pub time: C::Scalar,
    /// The setpoint $q_d(t_k)$, $\dot{q}_d(t_k)$, $\ddot{q}_d(t_k)$.
    pub setpoint: Setpoint<C>,
}

impl<C: Configuration> Copy for TrajectoryPoint<C>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Owned<C::Scalar, C::Dim>: Copy,
{
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy> TrajectoryPoint<C>
where
    DefaultAllocator: Allocator<C::Dim>,
{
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
    pub const fn new(time: T, setpoint: Setpoint<C>) -> Self {
        Self { time, setpoint }
    }

    fn zero() -> Self {
        Self::new(T::zero(), Setpoint::hold(C::origin()))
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
/// let trajectory = Trajectory::<Vector3<f64>, 16>::from_points(&points)?;
/// assert_eq!(trajectory.len(), 2);
/// assert_eq!(trajectory.points(), &points);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Trajectory<C: Configuration, const CAP: usize>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    points: FixedVec<TrajectoryPoint<C>, CAP>,
}

impl<C: Configuration, const CAP: usize> Copy for Trajectory<C, CAP>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Owned<C::Scalar, C::Dim>: Copy,
{
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Default for Trajectory<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Trajectory<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Creates an empty trajectory.
    ///
    /// # Returns
    ///
    /// A trajectory with no samples and room for `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector6;
    /// use orientate::Trajectory;
    ///
    /// let trajectory = Trajectory::<Vector6<f32>, 32>::new();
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
    ///     Trajectory::<Vector1<f64>, 2>::from_points(&repeated),
    ///     Err(GuidanceError::InvalidParameter), // equal times are not increasing
    /// );
    /// ```
    pub fn from_points(points: &[TrajectoryPoint<C>]) -> Result<Self, GuidanceError> {
        let mut trajectory = Self::new();
        for point in points {
            trajectory.push(point.clone())?;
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
    /// [`GuidanceError::InvalidParameter`] if the position fails [`Configuration::is_valid`], if
    /// the time is not later than the last stored time, or if it is so far after the first that
    /// the span $t - t_0$ overflows, and
    /// [`GuidanceError::CapacityExceeded`] if the trajectory already holds `CAP` samples. On
    /// `Err` the trajectory is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Setpoint, Trajectory, TrajectoryPoint};
    ///
    /// let mut trajectory = Trajectory::<Vector1<f64>, 1>::new();
    /// trajectory.push(TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(1.0))))?;
    /// assert_eq!(
    ///     trajectory.push(TrajectoryPoint::new(1.0, Setpoint::hold(Vector1::new(2.0)))),
    ///     Err(GuidanceError::CapacityExceeded { capacity: 1 }),
    /// );
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn push(&mut self, point: TrajectoryPoint<C>) -> Result<(), GuidanceError> {
        let time = finite(point.time)?;
        if !point.setpoint.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        if !point.setpoint.position.is_valid() {
            return Err(GuidanceError::InvalidParameter);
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
    /// use nalgebra::Vector2;
    /// use orientate::Trajectory;
    ///
    /// assert!(Trajectory::<Vector2<f64>, 4>::new().points().is_empty());
    /// ```
    pub fn points(&self) -> &[TrajectoryPoint<C>] {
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
    /// use nalgebra::Vector2;
    /// use orientate::Trajectory;
    ///
    /// assert_eq!(Trajectory::<Vector2<f64>, 4>::new().len(), 0);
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
    /// use nalgebra::Vector2;
    /// use orientate::Trajectory;
    ///
    /// assert!(Trajectory::<Vector2<f64>, 4>::new().is_empty());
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
    /// use nalgebra::Vector2;
    /// use orientate::Trajectory;
    ///
    /// assert_eq!(Trajectory::<Vector2<f64>, 4>::new().capacity(), 4);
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
    /// assert_eq!(Trajectory::<Vector1<f64>, 2>::from_points(&points)?.duration(), Some(3.0));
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
    /// let mut trajectory = Trajectory::<Vector1<f64>, 2>::new();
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
impl<C, const CAP: usize> serde::Serialize for Trajectory<C, CAP>
where
    C: Configuration + serde::Serialize,
    C::Scalar: Copy + serde::Serialize,
    DefaultAllocator: Allocator<C::Dim>,
    Tangent<C>: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.points().serialize(serializer)
    }
}

/// Reads a sequence of points, pushing each one so its order and the capacity are checked.
#[cfg(feature = "serde")]
impl<'de, C, const CAP: usize> serde::Deserialize<'de> for Trajectory<C, CAP>
where
    C: Configuration + serde::Deserialize<'de>,
    C::Scalar: Copy + serde::Deserialize<'de>,
    DefaultAllocator: Allocator<C::Dim>,
    Tangent<C>: serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_seq(TrajectoryVisitor(core::marker::PhantomData))
    }
}

/// Builds a [`Trajectory`] from a serialized sequence without allocating.
#[cfg(feature = "serde")]
#[derive(Debug)]
struct TrajectoryVisitor<C, const CAP: usize>(core::marker::PhantomData<C>);

#[cfg(feature = "serde")]
impl<'de, C, const CAP: usize> serde::de::Visitor<'de> for TrajectoryVisitor<C, CAP>
where
    C: Configuration + serde::Deserialize<'de>,
    C::Scalar: Copy + serde::Deserialize<'de>,
    DefaultAllocator: Allocator<C::Dim>,
    Tangent<C>: serde::Deserialize<'de>,
{
    type Value = Trajectory<C, CAP>;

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

/// How [`ViaPoints`] joins consecutive trajectory points.
///
/// # Examples
///
/// ```
/// use orientate::Interpolation;
///
/// // Cubic matches position and velocity at each point; quintic matches acceleration too.
/// assert_ne!(Interpolation::Cubic, Interpolation::Quintic);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Interpolation {
    /// Cubic Hermite, with continuous velocity ($C^1$).
    ///
    /// Matches position and velocity at each point. The stored accelerations are ignored, and
    /// the acceleration jumps at each point.
    Cubic,
    /// Quintic Hermite, with continuous acceleration ($C^2$).
    ///
    /// Matches position, velocity and acceleration at each point.
    Quintic,
}

/// A [`Trajectory`] sampled between its points by piecewise Hermite polynomials.
///
/// Only for vector configurations, `SVector<T, N>`. On a curved space such as $SO(3)$ the
/// velocity at the end of an interval lives in a different tangent space from the start, so
/// matching it needs a Jacobian that this crate does not have yet.
///
/// Between points $k$ and $k + 1$, with $h_k = t_{k+1} - t_k$ and
/// $\tau = (t - (t_k - t_0)) / h_k \in [0, 1)$, where $t$ is reference time (zero at the first
/// point), each axis follows the polynomial that matches both points:
///
/// ```math
/// q(\tau) = q_k + c_1 \tau + c_2 \tau^2 + c_3 \tau^3 + c_4 \tau^4 + c_5 \tau^5, \qquad
/// \dot{q} = \frac{1}{h_k} \frac{dq}{d\tau}, \qquad
/// \ddot{q} = \frac{1}{h_k^2} \frac{d^2 q}{d\tau^2}
/// ```
///
/// With $\Delta = q_{k+1} - q_k$, the cubic ($c_4 = c_5 = 0$) matches position and velocity:
///
/// ```math
/// c_1 = h \dot{q}_k, \quad
/// c_2 = 3\Delta - 2h \dot{q}_k - h \dot{q}_{k+1}, \quad
/// c_3 = -2\Delta + h \dot{q}_k + h \dot{q}_{k+1}
/// ```
///
/// and the quintic matches acceleration too:
///
/// ```math
/// \begin{aligned}
/// c_1 &= h \dot{q}_k, \qquad c_2 = \tfrac{1}{2} h^2 \ddot{q}_k, \\
/// c_3 &= 10\Delta - 6h \dot{q}_k - 4h \dot{q}_{k+1}
///   - \tfrac{3}{2} h^2 \ddot{q}_k + \tfrac{1}{2} h^2 \ddot{q}_{k+1}, \\
/// c_4 &= -15\Delta + 8h \dot{q}_k + 7h \dot{q}_{k+1}
///   + \tfrac{3}{2} h^2 \ddot{q}_k - h^2 \ddot{q}_{k+1}, \\
/// c_5 &= 6\Delta - 3h \dot{q}_k - 3h \dot{q}_{k+1}
///   - \tfrac{1}{2} h^2 \ddot{q}_k + \tfrac{1}{2} h^2 \ddot{q}_{k+1}
/// \end{aligned}
/// ```
///
/// Reference time runs from the first point, $t = 0$ at $t_0$, to the last, $T = t_{n-1} - t_0$.
/// At each point's time the sample is that point exactly (its position and velocity, and for
/// the quintic its acceleration). The quintic's acceleration is continuous while $h_k^2$ is a
/// normal float, so for $h_k$ above about $10^{-154}$ s in `f64` ($10^{-19}$ s in `f32`); on a
/// shorter interval the $h_k^2 \ddot{q}$ terms underflow. Before the start the first configuration is held at rest; from
/// $T$ on, the last configuration is held at rest, so a trajectory that ends in motion stops
/// there. End it with zero velocity and acceleration for a smooth stop.
///
/// A quintic between two points at rest is the minimum-jerk profile.
///
/// [`ViaPoints::new`] checks only that samples stay finite; it does not know any velocity or
/// acceleration limit, so a replan from a moving state can silently exceed one. Use
/// [`ViaPoints::with_limits`] to refuse that, or read
/// [`peak_velocity`](ViaPoints::peak_velocity) and
/// [`peak_acceleration`](ViaPoints::peak_acceleration) and lengthen the duration until the peaks
/// fit: the two-point retarget from the current setpoint to the goal at rest, at a duration
/// [`ViaPoints::with_limits`] accepts, is the limited way to change goal mid-move.
///
/// # Invariant
///
/// The trajectory has at least one point, the reference times $t_k - t_0$ are strictly
/// increasing (so every interval can be sampled), and on every interval the bounds
/// $\sum_i |c_i|$, $\sum_i i |c_i| / h$ and $\sum_i i (i - 1) |c_i| / h^2$ are finite, so every
/// sample is finite.
///
/// # Examples
///
/// Three joint-space via points, the middle one passed through in motion:
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::{GuidanceError, Interpolation, Reference, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
///
/// let points = [
///     TrajectoryPoint::new(0.0, Setpoint::hold(Vector2::new(0.0, 0.0))),
///     TrajectoryPoint::new(1.0, Setpoint::new(Vector2::new(0.5, 1.0), Vector2::new(1.0, 0.0), Vector2::zeros())),
///     TrajectoryPoint::new(2.0, Setpoint::hold(Vector2::new(1.0, 1.0))),
/// ];
/// let trajectory = Trajectory::<Vector2<f64>, 8>::from_points(&points)?;
/// let via_points = ViaPoints::new(trajectory, Interpolation::Quintic)?;
/// assert_eq!(via_points.duration(), 2.0);
/// assert_eq!(via_points.sample(1.0)?, points[1].setpoint);
/// assert_eq!(via_points.sample(5.0)?, Setpoint::hold(Vector2::new(1.0, 1.0)));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ViaPoints<C: Configuration, const CAP: usize>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    trajectory: Trajectory<C, CAP>,
    interpolation: Interpolation,
}

impl<C: Configuration, const CAP: usize> Copy for ViaPoints<C, CAP>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
    Owned<C::Scalar, C::Dim>: Copy,
{
}

impl<T: RealField + Copy, const N: usize, const CAP: usize> ViaPoints<SVector<T, N>, CAP> {
    /// Checks every interval of a trajectory and prepares it for sampling.
    ///
    /// # Arguments
    ///
    /// * `trajectory` - The points to pass through, at least one.
    /// * `interpolation` - How to join consecutive points.
    ///
    /// # Returns
    ///
    /// The via points.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::InvalidParameter`] if the trajectory is empty; if two reference times
    /// $t_k - t_0$ round to the same value (a gap far smaller than the first time's precision),
    /// since that interval could never be sampled; or if an interval's bounds overflow. That is
    /// when an interval is too short for its change in position, velocity or acceleration, or,
    /// within a few orders of magnitude of the largest float, when the sum of its coefficients
    /// overflows even though the motion itself would not.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Interpolation, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
    ///
    /// let empty = Trajectory::<Vector1<f64>, 4>::new();
    /// assert_eq!(ViaPoints::new(empty, Interpolation::Cubic), Err(GuidanceError::InvalidParameter));
    ///
    /// // 1e300 m in 1e-10 s: the polynomial's acceleration overflows.
    /// let points = [
    ///     TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(0.0))),
    ///     TrajectoryPoint::new(1e-10, Setpoint::hold(Vector1::new(1e300))),
    /// ];
    /// let abrupt = Trajectory::<Vector1<f64>, 4>::from_points(&points)?;
    /// assert_eq!(ViaPoints::new(abrupt, Interpolation::Quintic), Err(GuidanceError::InvalidParameter));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn new(
        trajectory: Trajectory<SVector<T, N>, CAP>,
        interpolation: Interpolation,
    ) -> Result<Self, GuidanceError> {
        if trajectory.is_empty() {
            return Err(GuidanceError::InvalidParameter);
        }
        let points = trajectory.points();
        let first_time = points.first().map_or_else(T::zero, |first| first.time);
        for interval in points.windows(2) {
            if let [start, end] = interval {
                // `sample` locates an interval by reference time; one of zero width there would
                // never be sampled, and its start's own time would return its end.
                if end.time - first_time <= start.time - first_time {
                    return Err(GuidanceError::InvalidParameter);
                }
                Polynomial::new(start, end, interpolation).check_bounds()?;
            }
        }
        Ok(Self {
            trajectory,
            interpolation,
        })
    }

    /// The trajectory being sampled.
    ///
    /// # Returns
    ///
    /// The stored points.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Interpolation, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
    ///
    /// let point = TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(1.0)));
    /// let trajectory = Trajectory::<Vector1<f64>, 4>::from_points(&[point])?;
    /// assert_eq!(ViaPoints::new(trajectory, Interpolation::Cubic)?.trajectory().len(), 1);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn trajectory(&self) -> &Trajectory<SVector<T, N>, CAP> {
        &self.trajectory
    }

    /// How consecutive points are joined.
    ///
    /// # Returns
    ///
    /// The interpolation.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Interpolation, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
    ///
    /// let point = TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(1.0)));
    /// let trajectory = Trajectory::<Vector1<f64>, 4>::from_points(&[point])?;
    /// let via_points = ViaPoints::new(trajectory, Interpolation::Quintic)?;
    /// assert_eq!(via_points.interpolation(), Interpolation::Quintic);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn interpolation(&self) -> Interpolation {
        self.interpolation
    }

    /// Checks a trajectory against per-axis velocity and acceleration limits.
    ///
    /// As [`ViaPoints::new`], plus the limits: the peaks are the exact [`peak_velocity`](Self::peak_velocity) and
    /// [`peak_acceleration`](Self::peak_acceleration): unlike [`ViaPoints::new`], which only
    /// checks that samples stay finite, this refuses a trajectory whose motion exceeds a limit,
    /// however short an interval its points were given. A replan from a moving state picks its
    /// duration this way: build the two-point trajectory from the current setpoint to the goal at
    /// rest, and lengthen (or shorten) the duration until this accepts it.
    ///
    /// # Arguments
    ///
    /// * `trajectory` - The points to pass through, at least one.
    /// * `interpolation` - How to join consecutive points.
    /// * `max_velocity` - The limit $v_{\max,j} > 0$ on each $|\dot{q}_j|$.
    /// * `max_acceleration` - The limit $a_{\max,j} > 0$ on each $|\ddot{q}_j|$.
    ///
    /// # Returns
    ///
    /// The via points, if no axis exceeds its limit anywhere.
    ///
    /// # Errors
    ///
    /// As [`ViaPoints::new`], and [`GuidanceError::NonFinite`] if a limit contains a NaN or
    /// $\pm\infty$, [`GuidanceError::InvalidParameter`] if a limit is not $> 0$ or if a peak
    /// velocity or acceleration exceeds its limit.
    ///
    /// # Examples
    ///
    /// Retargeting from a moving start to a goal at rest: 1 s is too fast for a 1 m/s limit, 4 s
    /// is not.
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Interpolation, Reference, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
    ///
    /// fn retarget(duration: f64) -> Result<ViaPoints<nalgebra::Vector1<f64>, 4>, GuidanceError> {
    ///     let moving = Setpoint::new(Vector1::new(0.0), Vector1::new(0.5), Vector1::zeros());
    ///     let points = [
    ///         TrajectoryPoint::new(0.0, moving),
    ///         TrajectoryPoint::new(duration, Setpoint::hold(Vector1::new(2.0))),
    ///     ];
    ///     let trajectory = Trajectory::<Vector1<f64>, 4>::from_points(&points)?;
    ///     let limits = Vector1::new(1.0);
    ///     ViaPoints::with_limits(trajectory, Interpolation::Quintic, limits, limits)
    /// }
    ///
    /// assert_eq!(retarget(1.0), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(retarget(4.0)?.duration(), 4.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn with_limits(
        trajectory: Trajectory<SVector<T, N>, CAP>,
        interpolation: Interpolation,
        max_velocity: SVector<T, N>,
        max_acceleration: SVector<T, N>,
    ) -> Result<Self, GuidanceError> {
        for limit in max_velocity.iter().chain(max_acceleration.iter()) {
            positive(*limit)?;
        }
        let via_points = Self::new(trajectory, interpolation)?;
        let (peak_velocity, peak_acceleration) = via_points.peaks();
        let within = peak_velocity
            .iter()
            .zip(max_velocity.iter())
            .chain(peak_acceleration.iter().zip(max_acceleration.iter()))
            .all(|(peak, limit)| peak <= limit);
        if within {
            Ok(via_points)
        } else {
            Err(GuidanceError::InvalidParameter)
        }
    }

    /// The largest velocity magnitude each axis reaches.
    ///
    /// ```math
    /// \max_t |\dot{q}_j(t)| \quad \text{over } t \in [0, T]
    /// ```
    ///
    /// per axis $j$, exact for the piecewise polynomial: a velocity extremum on an interval sits
    /// at an endpoint or where the acceleration vanishes, and the acceleration is monotonic
    /// between the interval's jerk roots, so each such zero is bracketed and bisected. Outside
    /// $[0, T]$ the reference holds at rest, so a single-point trajectory peaks at zero.
    ///
    /// # Returns
    ///
    /// The per-axis peak $|\dot{q}_j|$, to within the bisection's last bit.
    ///
    /// # Examples
    ///
    /// A rest-to-rest quintic over 1 m in 1 s peaks at the minimum-jerk rate $15/8$ m/s.
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Interpolation, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
    ///
    /// let points = [
    ///     TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(0.0))),
    ///     TrajectoryPoint::new(1.0, Setpoint::hold(Vector1::new(1.0))),
    /// ];
    /// let trajectory = Trajectory::<Vector1<f64>, 4>::from_points(&points)?;
    /// let via_points = ViaPoints::new(trajectory, Interpolation::Quintic)?;
    /// assert_eq!(via_points.peak_velocity(), Vector1::new(15.0 / 8.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn peak_velocity(&self) -> SVector<T, N> {
        self.peaks().0
    }

    /// The largest acceleration magnitude each axis reaches.
    ///
    /// ```math
    /// \max_t |\ddot{q}_j(t)| \quad \text{over } t \in [0, T]
    /// ```
    ///
    /// per axis $j$, exact for the piecewise polynomial: an acceleration extremum on an interval
    /// sits at an endpoint or where the jerk vanishes, and those roots are the candidates
    /// [`peak_velocity`](Self::peak_velocity) brackets its acceleration zeros between. Outside
    /// $[0, T]$ the reference holds at rest, so a single-point trajectory peaks at zero.
    ///
    /// # Returns
    ///
    /// The per-axis peak $|\ddot{q}_j|$.
    ///
    /// # Examples
    ///
    /// A rest-to-rest quintic over 1 m in 1 s peaks at $10\sqrt{3}/3$ m/s².
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Interpolation, Setpoint, Trajectory, TrajectoryPoint, ViaPoints};
    ///
    /// let points = [
    ///     TrajectoryPoint::new(0.0, Setpoint::hold(Vector1::new(0.0))),
    ///     TrajectoryPoint::new(1.0, Setpoint::hold(Vector1::new(1.0))),
    /// ];
    /// let trajectory = Trajectory::<Vector1<f64>, 4>::from_points(&points)?;
    /// let via_points = ViaPoints::new(trajectory, Interpolation::Quintic)?;
    /// let expected = Vector1::new(10.0 * 3.0_f64.sqrt() / 3.0);
    /// assert!((via_points.peak_acceleration() - expected).amax() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn peak_acceleration(&self) -> SVector<T, N> {
        self.peaks().1
    }

    /// Every interval's per-axis peaks, gathered by evaluating at each interval's candidate
    /// times (and, at those times, every axis: a sample's other axes only ever pull their own
    /// peaks toward values they truly reach).
    fn peaks(&self) -> (SVector<T, N>, SVector<T, N>) {
        let mut peak_velocity = SVector::zeros();
        let mut peak_acceleration = SVector::zeros();
        for interval in self.trajectory.points().windows(2) {
            if let [start, end] = interval {
                Polynomial::new(start, end, self.interpolation)
                    .accumulate_peaks(&mut peak_velocity, &mut peak_acceleration);
            }
        }
        (peak_velocity, peak_acceleration)
    }
}

impl<T: RealField + Copy, const N: usize, const CAP: usize> Reference for ViaPoints<SVector<T, N>, CAP> {
    type Scalar = T;
    type Setpoint = Setpoint<SVector<T, N>>;

    /// $T = t_{n-1} - t_0$, finite by the trajectory's invariant.
    fn duration(&self) -> T {
        self.trajectory.duration().unwrap_or_else(T::zero)
    }

    /// Finds the interval holding $t$ by binary search on $t_k - t_0$, then evaluates its
    /// polynomial at $\tau = (t - (t_k - t_0)) / h_k$, clamped to $[0, 1]$ against rounding.
    fn sample(&self, time: T) -> Result<Setpoint<SVector<T, N>>, GuidanceError> {
        let time = finite(time)?;
        let points = self.trajectory.points();
        let (Some(first), Some(last)) = (points.first(), points.last()) else {
            return Err(GuidanceError::InvalidParameter);
        };
        if time < T::zero() {
            return Ok(Setpoint::hold(first.setpoint.position));
        }
        if time >= last.time - first.time {
            return Ok(Setpoint::hold(last.setpoint.position));
        }
        let following = points.partition_point(|point| point.time - first.time <= time);
        let interval = following.saturating_sub(1).min(points.len().saturating_sub(2));
        let Some([start, end, ..]) = points.get(interval..) else {
            return Ok(Setpoint::hold(last.setpoint.position));
        };
        let normalized_time = ((time - (start.time - first.time)) / (end.time - start.time)).clamp(T::zero(), T::one());
        let setpoint = Polynomial::new(start, end, self.interpolation).evaluate(normalized_time);
        if setpoint.is_finite() {
            Ok(setpoint)
        } else {
            Err(GuidanceError::NonFinite)
        }
    }
}

/// One interval's Hermite polynomial, $q(\tau) = q_k + \sum_{i=1}^{5} c_i \tau^i$, per axis.
struct Polynomial<T: RealField + Copy, const N: usize> {
    start_position: SVector<T, N>,
    start_velocity: SVector<T, N>,
    /// $\ddot{q}(0)$: the stored $\ddot{q}_k$ for the quintic, $2 c_2 / h^2$ for the cubic.
    start_acceleration: SVector<T, N>,
    linear: SVector<T, N>,
    quadratic: SVector<T, N>,
    cubic: SVector<T, N>,
    quartic: SVector<T, N>,
    quintic: SVector<T, N>,
    /// The interval length $h_k > 0$.
    step: T,
}

impl<T: RealField + Copy, const N: usize> Polynomial<T, N> {
    /// The coefficients $c_1, \dots, c_5$ that match both ends (see [`ViaPoints`]).
    fn new(
        start: &TrajectoryPoint<SVector<T, N>>,
        end: &TrajectoryPoint<SVector<T, N>>,
        interpolation: Interpolation,
    ) -> Self {
        let step = end.time - start.time;
        let (position, velocity, acceleration) = (
            start.setpoint.position,
            start.setpoint.velocity,
            start.setpoint.acceleration,
        );
        let displacement = end.setpoint.position - position;
        let start_slope = velocity * step;
        let end_slope = end.setpoint.velocity * step;
        let zero = SVector::zeros();
        match interpolation {
            Interpolation::Cubic => {
                let quadratic = displacement * constant::<T>(3.0) - start_slope * constant::<T>(2.0) - end_slope;
                Self {
                    start_position: position,
                    start_velocity: velocity,
                    start_acceleration: quadratic * constant::<T>(2.0) / step / step,
                    linear: start_slope,
                    quadratic,
                    cubic: displacement * constant::<T>(-2.0) + start_slope + end_slope,
                    quartic: zero,
                    quintic: zero,
                    step,
                }
            }
            Interpolation::Quintic => {
                let start_curvature = acceleration * (step * step);
                let end_curvature = end.setpoint.acceleration * (step * step);
                let half = constant::<T>(0.5);
                let three_halves = constant::<T>(1.5);
                Self {
                    start_position: position,
                    start_velocity: velocity,
                    start_acceleration: acceleration,
                    linear: start_slope,
                    quadratic: start_curvature * half,
                    cubic: displacement * constant::<T>(10.0)
                        - start_slope * constant::<T>(6.0)
                        - end_slope * constant::<T>(4.0)
                        - start_curvature * three_halves
                        + end_curvature * half,
                    quartic: displacement * constant::<T>(-15.0)
                        + start_slope * constant::<T>(8.0)
                        + end_slope * constant::<T>(7.0)
                        + start_curvature * three_halves
                        - end_curvature,
                    quintic: displacement * constant::<T>(6.0)
                        - start_slope * constant::<T>(3.0)
                        - end_slope * constant::<T>(3.0)
                        - start_curvature * half
                        + end_curvature * half,
                    step,
                }
            }
        }
    }

    /// Checks that the polynomial and its derivatives are bounded by finite values on
    /// $\tau \in [0, 1]$:
    ///
    /// ```math
    /// |q| \le |q_k| + \sum_i |c_i|, \qquad
    /// |\dot{q}| \le |\dot{q}_k| + \frac{1}{h} \sum_{i \ge 2} i |c_i|, \qquad
    /// |\ddot{q}| \le |\ddot{q}(0)| + \frac{1}{h^2} \sum_{i \ge 3} i (i - 1) |c_i|
    /// ```
    fn check_bounds(&self) -> Result<(), GuidanceError> {
        let (linear, quadratic, cubic, quartic, quintic) = (
            self.linear.abs(),
            self.quadratic.abs(),
            self.cubic.abs(),
            self.quartic.abs(),
            self.quintic.abs(),
        );
        let position = self.start_position.abs() + linear + quadratic + cubic + quartic + quintic;
        let velocity = self.start_velocity.abs()
            + (quadratic * constant::<T>(2.0)
                + cubic * constant::<T>(3.0)
                + quartic * constant::<T>(4.0)
                + quintic * constant::<T>(5.0))
                / self.step;
        let acceleration = self.start_acceleration.abs()
            + (cubic * constant::<T>(6.0) + quartic * constant::<T>(12.0) + quintic * constant::<T>(20.0))
                / self.step
                / self.step;
        for bound in [&position, &velocity, &acceleration] {
            finite_vector(bound).map_err(|_| GuidanceError::InvalidParameter)?;
        }
        Ok(())
    }

    /// Evaluates $q$, $\dot{q}$ and $\ddot{q}$ at $\tau$ in Horner form. Velocity and
    /// acceleration are written as their value at $\tau = 0$ plus a multiple of $\tau$, so each
    /// point's stored values come back exactly. Each multiple is divided by $h$ last, once or
    /// twice, the same way `check_bounds` divides, so with $\tau \le 1$ it stays within the
    /// bounds proved finite there, even when $1 / h^2$ alone would overflow.
    fn evaluate(&self, normalized_time: T) -> Setpoint<SVector<T, N>> {
        let position = self.start_position
            + (self.linear
                + (self.quadratic
                    + (self.cubic + (self.quartic + self.quintic * normalized_time) * normalized_time)
                        * normalized_time)
                    * normalized_time)
                * normalized_time;
        let velocity = self.start_velocity
            + (self.quadratic * constant::<T>(2.0)
                + (self.cubic * constant::<T>(3.0)
                    + (self.quartic * constant::<T>(4.0) + self.quintic * (constant::<T>(5.0) * normalized_time))
                        * normalized_time)
                    * normalized_time)
                * normalized_time
                / self.step;
        let acceleration = self.start_acceleration
            + (self.cubic * constant::<T>(6.0)
                + (self.quartic * constant::<T>(12.0) + self.quintic * (constant::<T>(20.0) * normalized_time))
                    * normalized_time)
                * normalized_time
                / self.step
                / self.step;
        Setpoint::new(position, velocity, acceleration)
    }

    /// Folds this interval's peak velocity and acceleration magnitudes into the accumulators.
    ///
    /// Candidates per axis are $\tau \in \{0, 1\}$, the jerk roots in $(0, 1)$ (where the
    /// acceleration is extremal) and the acceleration zeros between consecutive candidates
    /// (where the velocity is extremal; the acceleration is monotonic there, so a sign change
    /// brackets exactly one zero, bisected here).
    fn accumulate_peaks(&self, peak_velocity: &mut SVector<T, N>, peak_acceleration: &mut SVector<T, N>) {
        for (((cubic, quartic), quintic), start_acceleration) in self
            .cubic
            .iter()
            .zip(self.quartic.iter())
            .zip(self.quintic.iter())
            .zip(self.start_acceleration.iter())
        {
            let (first_root, second_root) = jerk_roots(*cubic, *quartic, *quintic);
            let partitions = [
                T::zero(),
                first_root.unwrap_or_else(T::one),
                second_root.unwrap_or_else(T::one),
                T::one(),
            ];
            for pair in partitions.windows(2) {
                if let [low, high] = pair {
                    for candidate in [*low, *high] {
                        let sample = self.evaluate(candidate);
                        *peak_velocity = peak_velocity.sup(&sample.velocity.abs());
                        *peak_acceleration = peak_acceleration.sup(&sample.acceleration.abs());
                    }
                    let low_acceleration =
                        acceleration_at(*start_acceleration, *cubic, *quartic, *quintic, self.step, *low);
                    let high_acceleration =
                        acceleration_at(*start_acceleration, *cubic, *quartic, *quintic, self.step, *high);
                    if *low < *high && low_acceleration * high_acceleration < T::zero() {
                        // Eighty halvings take any bracket past the scalar's precision; stop
                        // once the midpoint stops moving.
                        let (mut bracket_low, mut bracket_high) = (*low, *high);
                        let mut bracket_low_acceleration = low_acceleration;
                        let mut root = bracket_low;
                        for _ in 0..80 {
                            let middle = (bracket_low + bracket_high) * half::<T>();
                            if middle == bracket_low || middle == bracket_high {
                                root = middle;
                                break;
                            }
                            let middle_acceleration =
                                acceleration_at(*start_acceleration, *cubic, *quartic, *quintic, self.step, middle);
                            if middle_acceleration == T::zero() {
                                root = middle;
                                break;
                            }
                            if (middle_acceleration > T::zero()) == (bracket_low_acceleration > T::zero()) {
                                bracket_low = middle;
                                bracket_low_acceleration = middle_acceleration;
                            } else {
                                bracket_high = middle;
                            }
                            root = (bracket_low + bracket_high) * half::<T>();
                        }
                        let sample = self.evaluate(root);
                        *peak_velocity = peak_velocity.sup(&sample.velocity.abs());
                    }
                }
            }
        }
    }
}

/// One axis's acceleration at $\tau$, in the form [`Polynomial::evaluate`] computes it.
fn acceleration_at<T: RealField + Copy>(
    start_acceleration: T,
    cubic: T,
    quartic: T,
    quintic: T,
    step: T,
    normalized_time: T,
) -> T {
    start_acceleration
        + (cubic * constant::<T>(6.0)
            + (quartic * constant::<T>(12.0) + quintic * (constant::<T>(20.0) * normalized_time)) * normalized_time)
            * normalized_time
            / step
            / step
}

/// The roots in $(0, 1)$ of the jerk of one axis, $6c_3 + 24c_4 \tau + 60c_5 \tau^2$, in order.
///
/// The coefficients are scaled by their largest magnitude first, so the discriminant cannot
/// overflow; a double root is reported once (as both, which the caller tolerates).
fn jerk_roots<T: RealField + Copy>(cubic: T, quartic: T, quintic: T) -> (Option<T>, Option<T>) {
    let (quadratic, linear, constant_term) = (
        quintic * constant::<T>(60.0),
        quartic * constant::<T>(24.0),
        cubic * constant::<T>(6.0),
    );
    let scale = quadratic.abs().max(linear.abs()).max(constant_term.abs());
    if scale == T::zero() {
        return (None, None);
    }
    let (quadratic, linear, constant_term) = (quadratic / scale, linear / scale, constant_term / scale);
    let inside = |root: T| (root > T::zero() && root < T::one()).then_some(root);
    if quadratic == T::zero() {
        return if linear == T::zero() {
            (None, None)
        } else {
            (inside(-constant_term / linear), None)
        };
    }
    let discriminant = linear * linear - constant::<T>(4.0) * quadratic * constant_term;
    if discriminant < T::zero() {
        return (None, None);
    }
    // The stable form of the quadratic formula.
    let root_displacement = discriminant.sqrt();
    let quotient = if linear >= T::zero() {
        -half::<T>() * (linear + root_displacement)
    } else {
        -half::<T>() * (linear - root_displacement)
    };
    if quotient == T::zero() {
        return (inside(-linear / (quadratic + quadratic)), None);
    }
    let (first, second) = (quotient / quadratic, constant_term / quotient);
    let (first, second) = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    (inside(first), inside(second))
}

/// Half, as a scalar.
fn half<T: RealField + Copy>() -> T {
    constant::<T>(0.5)
}

#[cfg(test)]
mod tests {
    use super::{Trajectory, TrajectoryPoint};
    use crate::{GuidanceError, Setpoint};
    use nalgebra::{SVector, Vector2};

    fn sample(time: f64, position: f64) -> TrajectoryPoint<SVector<f64, 2>> {
        TrajectoryPoint::new(time, Setpoint::hold(Vector2::new(position, 0.0)))
    }

    #[test]
    fn rejections_leave_trajectory_unchanged() {
        let mut trajectory = Trajectory::<SVector<f64, 2>, 2>::new();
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
        let mut trajectory = Trajectory::<SVector<f64, 2>, 2>::default();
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
            Trajectory::<SVector<f64, 2>, 2>::from_points(&points),
            Err(GuidanceError::CapacityExceeded { capacity: 2 })
        );
        let trajectory = Trajectory::<SVector<f64, 2>, 3>::from_points(&points).unwrap();
        assert_eq!(trajectory.points(), &points);
    }

    #[test]
    fn clear_then_reuse_from_any_time() {
        let mut trajectory = Trajectory::<SVector<f32, 1>, 2>::new();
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
        let mut trajectory = Trajectory::<SVector<f64, 2>, 3>::new();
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
        let mut trajectory = Trajectory::<SVector<f64, 2>, 2>::new();
        trajectory.push(sample(5.0, 1.0)).unwrap();
        trajectory.clear();
        assert_eq!(trajectory, Trajectory::new());
        assert!(!format!("{trajectory:?}").contains("5.0"));
    }
}

#[cfg(test)]
mod via_point_tests {
    use super::{Interpolation, Trajectory, TrajectoryPoint, ViaPoints};
    use crate::{Guidance, GuidanceError, LinearSegment, Reference, Sampler, Setpoint};
    use nalgebra::{SVector, Vector1, Vector2};

    /// A known motion, sampled with its exact derivatives.
    type ExactSample = fn(f64) -> Setpoint<SVector<f64, 1>>;

    fn point(
        time: f64,
        position: [f64; 2],
        velocity: [f64; 2],
        acceleration: [f64; 2],
    ) -> TrajectoryPoint<SVector<f64, 2>> {
        TrajectoryPoint::new(
            time,
            Setpoint::new(
                Vector2::from(position),
                Vector2::from(velocity),
                Vector2::from(acceleration),
            ),
        )
    }

    /// Four points at uneven times, passed through in motion.
    fn points() -> [TrajectoryPoint<SVector<f64, 2>>; 4] {
        [
            point(0.0, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
            point(0.7, [0.4, -0.2], [0.9, -0.1], [0.5, 0.3]),
            point(1.9, [1.5, 0.6], [0.3, 0.8], [-1.0, 0.2]),
            point(3.0, [2.0, 1.0], [0.0, 0.0], [0.0, 0.0]),
        ]
    }

    fn via_points(interpolation: Interpolation) -> ViaPoints<SVector<f64, 2>, 8> {
        ViaPoints::new(Trajectory::from_points(&points()).unwrap(), interpolation).unwrap()
    }

    /// Central differences of position and velocity match velocity and acceleration inside each
    /// interval.
    fn assert_derivatives_consistent(via_points: &ViaPoints<SVector<f64, 2>, 8>) {
        let step = 1e-6;
        for index in 1..300_u32 {
            let time = via_points.duration() * f64::from(index) / 300.0;
            if points().iter().any(|point| (point.time - time).abs() < 2.0 * step) {
                continue;
            }
            let (before, now, after) = (
                via_points.sample(time - step).unwrap(),
                via_points.sample(time).unwrap(),
                via_points.sample(time + step).unwrap(),
            );
            assert!(((after.position - before.position) / (2.0 * step) - now.velocity).amax() < 1e-6);
            assert!(((after.velocity - before.velocity) / (2.0 * step) - now.acceleration).amax() < 1e-5);
        }
    }

    #[test]
    fn quintic_meets_every_point_exactly_and_is_continuous() {
        let quintic = via_points(Interpolation::Quintic);
        assert_eq!(quintic.duration(), 3.0);
        for point in &points()[..3] {
            assert_eq!(quintic.sample(point.time).unwrap(), point.setpoint);
        }
        for point in &points()[1..] {
            let from_the_left = quintic.sample(point.time - 1e-9).unwrap();
            assert!((from_the_left.position - point.setpoint.position).amax() < 1e-8);
            assert!((from_the_left.velocity - point.setpoint.velocity).amax() < 1e-7);
            assert!((from_the_left.acceleration - point.setpoint.acceleration).amax() < 1e-6);
        }
        assert_derivatives_consistent(&quintic);
    }

    #[test]
    fn cubic_meets_position_and_velocity_and_ignores_acceleration() {
        let cubic = via_points(Interpolation::Cubic);
        for point in &points()[..3] {
            let sample = cubic.sample(point.time).unwrap();
            assert_eq!(sample.position, point.setpoint.position);
            assert_eq!(sample.velocity, point.setpoint.velocity);
        }
        // The middle points' stored accelerations are not the cubic's.
        assert_ne!(
            cubic.sample(0.7).unwrap().acceleration,
            points()[1].setpoint.acceleration
        );
        for point in &points()[1..] {
            let from_the_left = cubic.sample(point.time - 1e-9).unwrap();
            assert!((from_the_left.position - point.setpoint.position).amax() < 1e-8);
            assert!((from_the_left.velocity - point.setpoint.velocity).amax() < 1e-7);
        }
        assert_derivatives_consistent(&cubic);
    }

    #[test]
    fn each_reproduces_a_polynomial_of_its_degree() {
        // q = t^5 - 2t^3 + t and q = t^3 - t, sampled with exact derivatives.
        let quintic = |time: f64| {
            let (position, velocity, acceleration) = (
                time.powi(5) - 2.0 * time.powi(3) + time,
                5.0 * time.powi(4) - 6.0 * time.powi(2) + 1.0,
                20.0 * time.powi(3) - 12.0 * time,
            );
            Setpoint::new(
                Vector1::new(position),
                Vector1::new(velocity),
                Vector1::new(acceleration),
            )
        };
        let cubic = |time: f64| {
            let (position, velocity, acceleration) = (time.powi(3) - time, 3.0 * time.powi(2) - 1.0, 6.0 * time);
            Setpoint::new(
                Vector1::new(position),
                Vector1::new(velocity),
                Vector1::new(acceleration),
            )
        };
        let cases: [(Interpolation, ExactSample); 2] =
            [(Interpolation::Quintic, quintic), (Interpolation::Cubic, cubic)];
        for (interpolation, exact) in cases {
            let samples = [0.0, 0.7, 2.0].map(|time| TrajectoryPoint::new(time, exact(time)));
            let trajectory = Trajectory::<SVector<f64, 1>, 4>::from_points(&samples).unwrap();
            let via_points = ViaPoints::new(trajectory, interpolation).unwrap();
            for index in 0..200_u32 {
                let time = 2.0 * f64::from(index) / 200.0;
                let (sample, expected) = (via_points.sample(time).unwrap(), exact(time));
                assert!(
                    (sample.position - expected.position).amax() < 1e-12,
                    "{interpolation:?} at {time}"
                );
                assert!(
                    (sample.velocity - expected.velocity).amax() < 1e-11,
                    "{interpolation:?} at {time}"
                );
                assert!(
                    (sample.acceleration - expected.acceleration).amax() < 1e-10,
                    "{interpolation:?} at {time}"
                );
            }
        }
    }

    #[test]
    fn two_points_at_rest_are_minimum_jerk() {
        let (start, goal) = (Vector2::new(1.0, -2.0), Vector2::new(4.0, 2.0));
        let samples = [
            TrajectoryPoint::new(0.0, Setpoint::hold(start)),
            TrajectoryPoint::new(2.5, Setpoint::hold(goal)),
        ];
        let quintic = ViaPoints::new(
            Trajectory::<SVector<f64, 2>, 2>::from_points(&samples).unwrap(),
            Interpolation::Quintic,
        )
        .unwrap();
        let minimum_jerk = LinearSegment::minimum_jerk(start, goal, 2.5).unwrap();
        for index in 0..=100_u32 {
            let time = 2.5 * f64::from(index) / 100.0;
            let (sample, expected) = (quintic.sample(time).unwrap(), minimum_jerk.sample(time).unwrap());
            assert!((sample.position - expected.position).amax() < 1e-12);
            assert!((sample.velocity - expected.velocity).amax() < 1e-12);
            assert!((sample.acceleration - expected.acceleration).amax() < 1e-12);
        }
    }

    #[test]
    fn holds_still_outside_the_trajectory() {
        // Starts and ends in motion: before the start and from the end on, it holds at rest.
        let samples = [
            point(10.0, [1.0, 1.0], [2.0, 0.0], [0.0, 0.0]),
            point(11.0, [3.0, 1.0], [2.0, 0.0], [0.0, 0.0]),
        ];
        let moving = ViaPoints::new(
            Trajectory::<SVector<f64, 2>, 2>::from_points(&samples).unwrap(),
            Interpolation::Cubic,
        )
        .unwrap();
        assert_eq!(moving.duration(), 1.0);
        assert_eq!(moving.sample(-0.1).unwrap(), Setpoint::hold(Vector2::new(1.0, 1.0)));
        assert_eq!(moving.sample(0.0).unwrap(), samples[0].setpoint);
        assert_eq!(moving.sample(1.0).unwrap(), Setpoint::hold(Vector2::new(3.0, 1.0)));
        assert_eq!(moving.sample(f64::MAX).unwrap(), Setpoint::hold(Vector2::new(3.0, 1.0)));
        assert_eq!(moving.sample(f64::NAN), Err(GuidanceError::NonFinite));

        let single = ViaPoints::new(
            Trajectory::<SVector<f64, 2>, 2>::from_points(&samples[..1]).unwrap(),
            Interpolation::Quintic,
        )
        .unwrap();
        assert_eq!(single.duration(), 0.0);
        assert_eq!(single.sample(0.0).unwrap(), Setpoint::hold(Vector2::new(1.0, 1.0)));
    }

    #[test]
    fn rejects_empty_and_overflowing_intervals() {
        assert_eq!(
            ViaPoints::new(Trajectory::<SVector<f64, 2>, 2>::new(), Interpolation::Quintic),
            Err(GuidanceError::InvalidParameter)
        );
        // A velocity of 1e300 over 1e-10 s: the cubic's acceleration overflows.
        let samples = [
            point(0.0, [0.0, 0.0], [1e300, 0.0], [0.0, 0.0]),
            point(1e-10, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
        ];
        let abrupt = Trajectory::<SVector<f64, 2>, 2>::from_points(&samples).unwrap();
        for interpolation in [Interpolation::Cubic, Interpolation::Quintic] {
            assert_eq!(
                ViaPoints::new(abrupt, interpolation),
                Err(GuidanceError::InvalidParameter)
            );
        }
    }

    #[test]
    fn rejects_reference_times_that_round_together() {
        // Offsets 1e6 and 1e6 + 1e-12 are the same float, so the interval between points 1 and 2
        // has zero width in reference time and point 1's own time would return point 2.
        let samples = [
            point(-1e6, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
            point(0.0, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
            point(1e-12, [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]),
            point(1.0, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
        ];
        let collapsed = Trajectory::<SVector<f64, 2>, 4>::from_points(&samples).unwrap();
        for interpolation in [Interpolation::Cubic, Interpolation::Quintic] {
            assert_eq!(
                ViaPoints::new(collapsed, interpolation),
                Err(GuidanceError::InvalidParameter)
            );
        }
    }

    #[test]
    fn tiny_intervals_stay_finite() {
        // h² is subnormal, so 1 / h² overflows: a hold between equal points must still be finite.
        for gap in [1e-160, 1e-300] {
            let samples = [
                point(0.0, [1.0, 2.0], [0.0, 0.0], [0.0, 0.0]),
                point(gap, [1.0, 2.0], [0.0, 0.0], [0.0, 0.0]),
            ];
            let trajectory = Trajectory::<SVector<f64, 2>, 2>::from_points(&samples).unwrap();
            for interpolation in [Interpolation::Cubic, Interpolation::Quintic] {
                let via_points = ViaPoints::new(trajectory, interpolation).unwrap();
                let sample = via_points.sample(gap * 0.5).unwrap();
                assert_eq!(
                    sample,
                    Setpoint::hold(Vector2::new(1.0, 2.0)),
                    "{interpolation:?}, gap {gap:e}"
                );
            }
        }
    }

    #[test]
    fn absolute_timestamps_keep_their_precision() {
        // The same points stamped with Unix time sample like ones starting at zero.
        let epoch = 1.7e9;
        let shifted = points().map(|point| TrajectoryPoint::new(point.time + epoch, point.setpoint));
        let stamped = ViaPoints::new(
            Trajectory::<SVector<f64, 2>, 8>::from_points(&shifted).unwrap(),
            Interpolation::Quintic,
        )
        .unwrap();
        let reference = via_points(Interpolation::Quintic);
        for index in 0..=50_u32 {
            let time = 3.0 * f64::from(index) / 50.0;
            let (sample, expected) = (stamped.sample(time).unwrap(), reference.sample(time).unwrap());
            assert!((sample.position - expected.position).amax() < 1e-6, "at {time}");
        }
    }

    #[test]
    fn sampler_plays_a_stored_trajectory_back() {
        let mut sampler = Sampler::new(via_points(Interpolation::Quintic));
        assert_eq!(sampler.update(&(), 0.1).unwrap(), points()[0].setpoint);
        for _ in 0..6 {
            sampler.update(&(), 0.1).unwrap();
        }
        let at_first_via_point = sampler.update(&(), 0.1 - 1e-12).unwrap();
        assert!((at_first_via_point.position - points()[1].setpoint.position).amax() < 1e-9);
        let end = sampler.update(&(), 10.0).unwrap();
        assert!(sampler.is_complete());
        assert_eq!(end, Setpoint::hold(points()[3].setpoint.position));
    }

    #[test]
    fn peaks_match_dense_sampling() {
        for interpolation in [Interpolation::Cubic, Interpolation::Quintic] {
            let via_points = via_points(interpolation);
            let (mut dense_velocity, mut dense_acceleration) = (SVector::<f64, 2>::zeros(), SVector::<f64, 2>::zeros());
            for index in 0..=10_000_u32 {
                let sample = via_points
                    .sample(via_points.duration() * f64::from(index) / 10_000.0)
                    .unwrap();
                dense_velocity = dense_velocity.sup(&sample.velocity.abs());
                dense_acceleration = dense_acceleration.sup(&sample.acceleration.abs());
            }
            let (peak_velocity, peak_acceleration) = (via_points.peak_velocity(), via_points.peak_acceleration());
            // The reported peak is never below a sampled value, and the grid misses the true peak
            // by far less than it separates the two interpolations' peaks.
            assert!((peak_velocity - dense_velocity).min() >= -1e-12, "{interpolation:?}");
            assert!((peak_velocity - dense_velocity).amax() < 1e-4, "{interpolation:?}");
            assert!(
                (peak_acceleration - dense_acceleration).min() >= -1e-12,
                "{interpolation:?}"
            );
            assert!(
                (peak_acceleration - dense_acceleration).amax() < 1e-3,
                "{interpolation:?}"
            );
        }
    }

    #[test]
    fn with_limits_refuses_a_retarget_that_is_too_fast() {
        let moving = Setpoint::new(Vector2::new(0.0, 0.0), Vector2::new(0.5, 0.0), Vector2::zeros());
        let limits = Vector2::new(1.0, 0.25);
        let build = |duration: f64| {
            let points = [
                TrajectoryPoint::new(0.0, moving),
                TrajectoryPoint::new(duration, Setpoint::hold(Vector2::new(2.0, 0.5))),
            ];
            ViaPoints::with_limits(
                Trajectory::<SVector<f64, 2>, 2>::from_points(&points).unwrap(),
                Interpolation::Quintic,
                limits,
                Vector2::repeat(1.0),
            )
        };
        assert_eq!(build(1.0), Err(GuidanceError::InvalidParameter));
        assert!(build(8.0).is_ok());
        // A bad limit is refused whatever the motion.
        let points = [
            TrajectoryPoint::new(0.0, moving),
            TrajectoryPoint::new(8.0, Setpoint::hold(Vector2::new(2.0, 0.5))),
        ];
        assert_eq!(
            ViaPoints::with_limits(
                Trajectory::<SVector<f64, 2>, 2>::from_points(&points).unwrap(),
                Interpolation::Quintic,
                Vector2::new(f64::NAN, 1.0),
                limits
            ),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            ViaPoints::with_limits(
                Trajectory::<SVector<f64, 2>, 2>::from_points(&points).unwrap(),
                Interpolation::Quintic,
                Vector2::zeros(),
                limits
            ),
            Err(GuidanceError::InvalidParameter)
        );
    }

    #[test]
    fn a_single_point_peaks_at_rest() {
        let samples = [point(3.0, [1.0, 2.0], [5.0, -5.0], [7.0, 7.0])];
        let single = ViaPoints::new(
            Trajectory::<SVector<f64, 2>, 2>::from_points(&samples).unwrap(),
            Interpolation::Quintic,
        )
        .unwrap();
        assert_eq!(single.peak_velocity(), SVector::<f64, 2>::zeros());
        assert_eq!(single.peak_acceleration(), SVector::<f64, 2>::zeros());
    }

    #[test]
    fn works_in_f32() {
        let samples = [
            TrajectoryPoint::new(0.0_f32, Setpoint::hold(Vector1::new(0.0))),
            TrajectoryPoint::new(1.0, Setpoint::hold(Vector1::new(1.0))),
        ];
        let quintic = ViaPoints::new(
            Trajectory::<SVector<f32, 1>, 2>::from_points(&samples).unwrap(),
            Interpolation::Quintic,
        )
        .unwrap();
        assert!((quintic.sample(0.5).unwrap().position.x - 0.5).abs() < 1e-6);
    }
}
