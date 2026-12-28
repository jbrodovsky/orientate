//! Waypoint sequencing: a fixed-capacity mission and the law that walks it.
//!
//! A [`Mission`] is an ordered list of up to `CAP` [`Waypoint`]s $q_0, q_1, \dots, q_{n-1}$,
//! plain data like a [`Trajectory`](crate::Trajectory). A [`Sequencer`] walks it one leg at a
//! time. Leg $i$ runs from $p_i$ to $q_i$, where $p_0$ is the configuration at the first update
//! and $p_i = q_{i-1}$ after that. Each update reads the configuration $q$, and waypoint $i$ is
//! reached once $q$ is inside its acceptance radius,
//!
//! ```math
//! \lVert q \boxminus q_i \rVert \le R_i,
//! ```
//!
//! or, under [`SwitchingRule::AcceptanceRadiusOrLegPlane`], once $q$ is past the plane through
//! $q_i$ normal to the leg:
//!
//! ```math
//! (q \boxminus q_i) \cdot \left( -(p_i \boxminus q_i) \right) \ge 0,
//! ```
//!
//! which for a vector is $(q - q_i) \cdot (q_i - p_i) \ge 0$. Waypoints live in any
//! [`Configuration`] space, so a mission of orientations works the same way, with radii in
//! radians.
//!
//! The sequencer then holds for the waypoint's hold time $t_h$, counted from the update that
//! reached it whatever the configuration does meanwhile, and starts the next leg. After the last
//! waypoint it is complete. One update makes every switch its configuration and time step allow,
//! so waypoints reached in the same update are passed in that update; a hold stops the cascade
//! until its time is up, or until [`Sequencer::end_hold`] ends it early.
//!
//! The sequencer is a [`Guidance`] law whose setpoint is its [`Progress`]: moving along a leg,
//! holding at a waypoint, complete, or aborted. The law below it acts on that: a
//! [`LinearSegment`](crate::LinearSegment) per leg for an arm, a path follower for a vehicle.
//!
//! # Examples
//!
//! A planar mission with a two-second hold at the corner:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
//!
//! let mission = Mission::<Vector2<f64>, 8>::from_waypoints(&[
//!     Waypoint::builder(Vector2::new(10.0, 0.0), 0.5).hold_time(2.0).build()?,
//!     Waypoint::new(Vector2::new(10.0, 10.0), 0.5)?,
//! ])?;
//! let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
//!
//! // The first update starts leg 0 from the current configuration.
//! let progress = sequencer.update(&Vector2::zeros(), 1.0)?;
//! assert!(matches!(progress, Progress::Moving { index: 0, .. }));
//!
//! // Inside the corner's radius: hold there for two seconds, then start leg 1.
//! let corner = Vector2::new(9.8, 0.1);
//! assert!(matches!(sequencer.update(&corner, 1.0)?, Progress::Holding { index: 0, .. }));
//! assert!(matches!(sequencer.update(&corner, 1.0)?, Progress::Holding { index: 0, .. }));
//! let progress = sequencer.update(&corner, 1.0)?;
//! assert_eq!(progress.target(), &Vector2::new(10.0, 10.0));
//!
//! // At the last waypoint the mission is complete.
//! sequencer.update(&Vector2::new(10.0, 9.9), 1.0)?;
//! assert!(sequencer.is_complete());
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{ComplexField, DefaultAllocator, RealField};

use crate::configuration::{Configuration, Tangent};
use crate::reference::compensated_sum;
use crate::storage::FixedVec;
use crate::time_scaling::constant;
use crate::validate::{positive, valid_configuration};
use crate::{Guidance, GuidanceError, Waypoint};

/// Up to `CAP` waypoints, in the order to reach them, stored inline.
///
/// Every waypoint was checked when it was built, so a mission holds only finite configurations
/// with positive radii; the order is the only thing the mission adds.
///
/// # Invariant
///
/// $n \le$ `CAP` waypoints. With the `serde` feature a mission is a sequence of waypoints;
/// deserializing checks each waypoint and pushes it through [`Mission::push`], so the invariant
/// holds for a mission uploaded over a link too, and nothing is allocated.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::{GuidanceError, Mission, Waypoint};
///
/// let waypoints = [
///     Waypoint::new(Vector3::new(0.0, 0.0, -10.0), 1.0)?,
///     Waypoint::new(Vector3::new(50.0, 0.0, -10.0), 1.0)?,
/// ];
/// let mission = Mission::<Vector3<f64>, 16>::from_waypoints(&waypoints)?;
/// assert_eq!(mission.len(), 2);
/// assert_eq!(mission.waypoints(), &waypoints);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mission<C: Configuration, const CAP: usize>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    waypoints: FixedVec<Waypoint<C>, CAP>,
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Default for Mission<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Mission<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Creates an empty mission.
    ///
    /// # Returns
    ///
    /// A mission with no waypoints and room for `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector6;
    /// use orientate::Mission;
    ///
    /// let mission = Mission::<Vector6<f32>, 32>::new();
    /// assert!(mission.is_empty());
    /// assert_eq!(mission.capacity(), 32);
    /// ```
    pub fn new() -> Self {
        Self {
            waypoints: FixedVec::new(Waypoint::placeholder()),
        }
    }

    /// Creates a mission from a slice of waypoints.
    ///
    /// # Arguments
    ///
    /// * `waypoints` - The waypoints, in the order to reach them.
    ///
    /// # Returns
    ///
    /// The mission holding every waypoint.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::CapacityExceeded`] if there are more than `CAP` waypoints.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, Waypoint};
    ///
    /// let waypoint = Waypoint::new(Vector1::new(1.0), 0.1)?;
    /// assert_eq!(
    ///     Mission::<Vector1<f64>, 2>::from_waypoints(&[waypoint; 3]),
    ///     Err(GuidanceError::CapacityExceeded { capacity: 2 }),
    /// );
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn from_waypoints(waypoints: &[Waypoint<C>]) -> Result<Self, GuidanceError> {
        let mut mission = Self::new();
        for waypoint in waypoints {
            mission.push(*waypoint)?;
        }
        Ok(mission)
    }

    /// Appends a waypoint after the last one.
    ///
    /// # Arguments
    ///
    /// * `waypoint` - The waypoint to reach after every stored one.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the waypoint is stored.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::CapacityExceeded`] if the mission already holds `CAP` waypoints. On
    /// `Err` the mission is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Mission, Waypoint};
    ///
    /// let mut mission = Mission::<Vector2<f64>, 1>::new();
    /// mission.push(Waypoint::new(Vector2::new(1.0, 0.0), 0.5)?)?;
    /// assert_eq!(
    ///     mission.push(Waypoint::new(Vector2::new(2.0, 0.0), 0.5)?),
    ///     Err(GuidanceError::CapacityExceeded { capacity: 1 }),
    /// );
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn push(&mut self, waypoint: Waypoint<C>) -> Result<(), GuidanceError> {
        self.waypoints.push(waypoint)
    }

    /// The stored waypoints.
    ///
    /// # Returns
    ///
    /// The waypoints, in the order to reach them.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::Mission;
    ///
    /// assert!(Mission::<Vector2<f64>, 4>::new().waypoints().is_empty());
    /// ```
    pub fn waypoints(&self) -> &[Waypoint<C>] {
        self.waypoints.as_slice()
    }

    /// The number of stored waypoints.
    ///
    /// # Returns
    ///
    /// The waypoint count $n \le$ `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::Mission;
    ///
    /// assert_eq!(Mission::<Vector2<f64>, 4>::new().len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.waypoints.as_slice().len()
    }

    /// Checks whether the mission has no waypoints.
    ///
    /// # Returns
    ///
    /// `true` if there are no waypoints.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::Mission;
    ///
    /// assert!(Mission::<Vector2<f64>, 4>::new().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.waypoints.as_slice().is_empty()
    }

    /// The maximum number of waypoints.
    ///
    /// # Returns
    ///
    /// `CAP`.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::Mission;
    ///
    /// assert_eq!(Mission::<Vector2<f64>, 4>::new().capacity(), 4);
    /// ```
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Removes every waypoint, keeping the capacity.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, Waypoint};
    ///
    /// let mut mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// mission.clear();
    /// assert!(mission.is_empty());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn clear(&mut self) {
        self.waypoints.clear();
    }
}

/// Writes the stored waypoints as a sequence.
#[cfg(feature = "serde")]
impl<C, const CAP: usize> serde::Serialize for Mission<C, CAP>
where
    C: Configuration + serde::Serialize,
    C::Scalar: Copy + serde::Serialize,
    DefaultAllocator: Allocator<C::Dim>,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.waypoints().serialize(serializer)
    }
}

/// Reads a sequence of waypoints, pushing each one so the capacity is checked.
#[cfg(feature = "serde")]
impl<'de, C, const CAP: usize> serde::Deserialize<'de> for Mission<C, CAP>
where
    C: Configuration + serde::Deserialize<'de>,
    C::Scalar: Copy + serde::Deserialize<'de>,
    DefaultAllocator: Allocator<C::Dim>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_seq(MissionVisitor(core::marker::PhantomData))
    }
}

/// Builds a [`Mission`] from a serialized sequence without allocating.
#[cfg(feature = "serde")]
#[derive(Debug)]
struct MissionVisitor<C, const CAP: usize>(core::marker::PhantomData<C>);

#[cfg(feature = "serde")]
impl<'de, C, const CAP: usize> serde::de::Visitor<'de> for MissionVisitor<C, CAP>
where
    C: Configuration + serde::Deserialize<'de>,
    C::Scalar: Copy + serde::Deserialize<'de>,
    DefaultAllocator: Allocator<C::Dim>,
{
    type Value = Mission<C, CAP>;

    fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "at most {CAP} waypoints")
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut waypoints: A) -> Result<Self::Value, A::Error> {
        let mut mission = Mission::new();
        // Each waypoint checks itself as it is read; the push checks the capacity.
        while let Some(waypoint) = waypoints.next_element()? {
            let index = mission.len();
            mission
                .push(waypoint)
                .map_err(|error| serde::de::Error::custom(format_args!("waypoint {index}: {error}")))?;
        }
        Ok(mission)
    }
}

/// When a [`Sequencer`] counts a waypoint as reached.
///
/// An arm stopping at each waypoint wants the radius alone, so nothing counts as reached until
/// the joints are close. A vehicle that may overshoot or pass to the side wants the leg plane as
/// well, so a miss still moves on rather than circling back.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
///
/// let mission = Mission::<Vector2<f64>, 4>::from_waypoints(&[
///     Waypoint::new(Vector2::new(10.0, 0.0), 1.0)?,
///     Waypoint::new(Vector2::new(20.0, 0.0), 1.0)?,
/// ])?;
/// // Five meters to the side of the first waypoint, but past it along the leg.
/// let wide = Vector2::new(10.5, 5.0);
/// for (rule, target) in [
///     (SwitchingRule::AcceptanceRadius, Vector2::new(10.0, 0.0)),
///     (SwitchingRule::AcceptanceRadiusOrLegPlane, Vector2::new(20.0, 0.0)),
/// ] {
///     let mut sequencer = Sequencer::new(mission, rule)?;
///     sequencer.update(&Vector2::zeros(), 0.1)?;
///     let progress = sequencer.update(&wide, 0.1)?;
///     assert!(matches!(progress, Progress::Moving { .. }));
///     assert_eq!(progress.target(), &target);
/// }
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SwitchingRule {
    /// Reached inside the acceptance radius, $\lVert q - q_i \rVert \le R_i$.
    AcceptanceRadius,
    /// Reached inside the acceptance radius, or past the leg plane.
    ///
    /// Past the plane means $(q - q_i) \cdot (q_i - p_i) \ge 0$. A leg of zero length has no
    /// plane, so its waypoint is reached by the radius alone.
    AcceptanceRadiusOrLegPlane,
}

/// Where a [`Sequencer`] is in its mission: the setpoint it returns.
///
/// Each variant carries what the law below the sequencer needs to act on it, so a consumer never
/// has to look a waypoint up by index. [`Progress::target`] gives the configuration to move
/// toward or hold at.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector1;
/// use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
///
/// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(2.0), 0.1)?])?;
/// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
/// let progress = sequencer.update(&Vector1::new(0.5), 0.01)?;
/// assert!(matches!(
///     progress,
///     Progress::Moving { index: 0, start, waypoint } if start.x == 0.5 && waypoint.configuration().x == 2.0
/// ));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Progress<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Moving along leg `index`, from `start` toward `waypoint`.
    Moving {
        /// The index $i$ of the waypoint the leg ends at.
        index: usize,
        /// The start of the leg, $p_i$.
        ///
        /// This is the previous waypoint, or the configuration at the first update for leg 0.
        start: C,
        /// The waypoint the leg ends at, $q_i$.
        waypoint: Waypoint<C>,
    },
    /// Holding at waypoint `index` until its hold time is up.
    Holding {
        /// The index $i$ of the waypoint being held.
        index: usize,
        /// The waypoint being held, $q_i$.
        waypoint: Waypoint<C>,
        /// The time held so far, in seconds, from zero at the update that reached it.
        elapsed: C::Scalar,
    },
    /// Every waypoint reached and held: hold at the last one.
    Complete {
        /// The last waypoint of the mission.
        waypoint: Waypoint<C>,
    },
    /// Stopped by [`Sequencer::abort`]: hold at the configuration it was given.
    Aborted {
        /// The configuration to hold.
        configuration: C,
    },
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy> Progress<C>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// The configuration to move toward or hold at.
    ///
    /// # Returns
    ///
    /// The waypoint's configuration $q_i$ while moving or holding, the last waypoint's once
    /// complete, and the abort configuration once aborted.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{Guidance, GuidanceError, Mission, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let goal = Vector2::new(3.0, 4.0);
    /// let mission = Mission::<Vector2<f64>, 4>::from_waypoints(&[Waypoint::new(goal, 0.1)?])?;
    /// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
    /// assert_eq!(sequencer.update(&Vector2::zeros(), 0.01)?.target(), &goal);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn target(&self) -> &C {
        match self {
            Self::Moving { waypoint, .. } | Self::Holding { waypoint, .. } | Self::Complete { waypoint } => {
                waypoint.configuration()
            }
            Self::Aborted { configuration } => configuration,
        }
    }
}

/// The guidance law that walks a [`Mission`], one leg at a time.
///
/// It reads the configuration $q$ (`State = C`) and returns its [`Progress`]. The
/// first update after [`Sequencer::new`] or [`Guidance::reset`] starts leg 0 from $q$; each
/// update then makes every switch the [`SwitchingRule`] and the hold times allow (see the
/// [module docs](self)). [`Sequencer::abort`] stops the mission until the next reset.
///
/// The radius decides how early the next leg starts. Following each leg with a rest-to-rest
/// segment, the reference is still moving at $\sqrt{2 a R}$ when it comes within $R$ of the
/// waypoint, for a deceleration $a$, and the next segment starts from rest. For an arm, keep $R$
/// near the joint resolution; to pass through waypoints without stopping, use via points instead.
///
/// # Examples
///
/// Following each leg with a minimum-jerk segment, as an arm would:
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::{
///     Guidance, GuidanceError, LinearSegment, Mission, Progress, Reference, Sequencer, SwitchingRule, Waypoint,
/// };
///
/// let goal = Vector2::new(1.0, 0.5);
/// let mission = Mission::<Vector2<f64>, 4>::from_waypoints(&[Waypoint::new(goal, 0.01)?])?;
/// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
/// let progress = sequencer.update(&Vector2::zeros(), 0.01)?;
/// assert!(matches!(progress, Progress::Moving { .. }));
/// if let Progress::Moving { start, waypoint, .. } = progress {
///     let segment = LinearSegment::minimum_jerk(start, *waypoint.configuration(), 2.0)?;
///     assert_eq!(segment.sample(2.0)?.position, goal);
/// }
/// # Ok::<(), GuidanceError>(())
/// ```
///
/// A waypoint's [`speed`](Waypoint::speed) is the caller's to apply: no law here reads it. Read
/// it from the moving progress and turn it into a limit on the leg's segment. The speed is a
/// norm $\lVert \dot{q} \rVert$ along the leg (for an orientation, rad/s along the geodesic), so
/// on a leg with displacement $\Delta q$ the per-axis limits it implies are
/// $v |\Delta q_j| / \lVert \Delta q \rVert$; on this axis-aligned leg that is just $v$ on the
/// moving axis:
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::{
///     Guidance, GuidanceError, LinearSegment, Mission, Progress, Reference, Sequencer, SwitchingRule, Waypoint,
/// };
///
/// let waypoint = Waypoint::builder(Vector2::new(10.0, 0.0), 0.01).speed(2.0).build()?;
/// let mission = Mission::<Vector2<f64>, 4>::from_waypoints(&[waypoint])?;
/// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
/// if let Progress::Moving { start, waypoint, .. } = sequencer.update(&Vector2::zeros(), 0.01)? {
///     let speed_limit = waypoint.speed().ok_or(GuidanceError::InvalidParameter)?;
///     let segment = LinearSegment::trapezoidal(
///         start,
///         *waypoint.configuration(),
///         Vector2::repeat(speed_limit),
///         Vector2::repeat(1.0),
///     )?;
///     // Cruising, the configuration-space speed is the waypoint's speed.
///     assert_eq!(segment.sample(3.5)?.velocity.norm(), speed_limit);
/// }
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sequencer<C: Configuration, const CAP: usize>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    mission: Mission<C, CAP>,
    /// The first waypoint of `mission`, which `new` checked exists.
    first_waypoint: Waypoint<C>,
    switching_rule: SwitchingRule,
    /// `None` before the first update after `new` or `reset`.
    progress: Option<Progress<C>>,
    /// The rounding error $c$ carried by the hold timer's compensated sum (see
    /// `reference::compensated_sum`), zero when a hold starts.
    hold_timer_error: C::Scalar,
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Sequencer<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Creates a sequencer at the start of a mission.
    ///
    /// # Arguments
    ///
    /// * `mission` - The waypoints to reach, in order; at least one.
    /// * `switching_rule` - When a waypoint counts as reached.
    ///
    /// # Returns
    ///
    /// The sequencer, before its first update.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::InvalidParameter`] if the mission has no waypoints.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Mission, Sequencer, SwitchingRule};
    ///
    /// let empty = Mission::<Vector2<f64>, 4>::new();
    /// assert_eq!(
    ///     Sequencer::new(empty, SwitchingRule::AcceptanceRadius),
    ///     Err(GuidanceError::InvalidParameter),
    /// );
    /// ```
    pub fn new(mission: Mission<C, CAP>, switching_rule: SwitchingRule) -> Result<Self, GuidanceError> {
        let first_waypoint = *mission.waypoints().first().ok_or(GuidanceError::InvalidParameter)?;
        Ok(Self {
            mission,
            first_waypoint,
            switching_rule,
            progress: None,
            hold_timer_error: T::zero(),
        })
    }

    /// The mission being walked.
    ///
    /// # Returns
    ///
    /// The mission, unchanged since [`Sequencer::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// let sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
    /// assert_eq!(sequencer.mission(), &mission);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn mission(&self) -> &Mission<C, CAP> {
        &self.mission
    }

    /// When a waypoint counts as reached.
    ///
    /// # Returns
    ///
    /// The switching rule given to [`Sequencer::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Mission, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// let sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane)?;
    /// assert_eq!(sequencer.switching_rule(), SwitchingRule::AcceptanceRadiusOrLegPlane);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn switching_rule(&self) -> SwitchingRule {
        self.switching_rule
    }

    /// Where the sequencer is in its mission.
    ///
    /// # Returns
    ///
    /// The progress the last update returned, or set by [`Sequencer::abort`], or `None` before
    /// the first update.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{Guidance, GuidanceError, Mission, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
    /// assert_eq!(sequencer.progress(), None);
    /// let progress = sequencer.update(&Vector1::new(0.0), 0.01)?;
    /// assert_eq!(sequencer.progress(), Some(progress));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn progress(&self) -> Option<Progress<C>> {
        self.progress
    }

    /// Checks whether every waypoint has been reached and held.
    ///
    /// # Returns
    ///
    /// `true` once the progress is [`Progress::Complete`]; an aborted mission is not complete.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{Guidance, GuidanceError, Mission, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(1.0), 0.1)?])?;
    /// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
    /// sequencer.update(&Vector1::new(0.0), 0.01)?;
    /// assert!(!sequencer.is_complete());
    /// sequencer.update(&Vector1::new(0.95), 0.01)?;
    /// assert!(sequencer.is_complete());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn is_complete(&self) -> bool {
        matches!(self.progress, Some(Progress::Complete { .. }))
    }

    /// Stops the mission and holds a configuration until the next reset.
    ///
    /// Every later update returns [`Progress::Aborted`] with this configuration; a second abort
    /// replaces it. [`Guidance::reset`] starts the mission again from leg 0.
    ///
    /// # Arguments
    ///
    /// * `configuration` - The configuration to hold, usually the current one.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the sequencer is aborted.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `configuration` contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if `configuration` fails [`Configuration::is_valid`].
    /// On `Err` the sequencer is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let mission = Mission::<Vector1<f64>, 4>::from_waypoints(&[Waypoint::new(Vector1::new(5.0), 0.1)?])?;
    /// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
    /// sequencer.update(&Vector1::new(0.0), 0.01)?;
    /// sequencer.abort(&Vector1::new(1.5))?;
    /// let held = Progress::Aborted { configuration: Vector1::new(1.5) };
    /// assert_eq!(sequencer.update(&Vector1::new(4.99), 0.01)?, held);
    /// sequencer.reset();
    /// assert!(matches!(sequencer.update(&Vector1::new(2.0), 0.01)?, Progress::Moving { index: 0, .. }));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn abort(&mut self, configuration: &C) -> Result<(), GuidanceError> {
        valid_configuration(configuration)?;
        self.progress = Some(Progress::Aborted {
            configuration: *configuration,
        });
        Ok(())
    }

    /// Ends the current hold now, as if its hold time were up.
    ///
    /// For a hold that ends on something the sequencer can't see, such as a vehicle's
    /// [`Loiter`](crate::vehicle::path::Loiter) finishing its turns: give the waypoint a hold
    /// time long enough to serve as a timeout, and end the hold early once the condition is met.
    /// The progress moves to the next leg, or to complete after the last waypoint, and the next
    /// update makes every switch from there as usual. Outside a hold nothing changes.
    ///
    /// # Returns
    ///
    /// `true` if a hold was ended, `false` if the sequencer was not holding.
    ///
    /// # Examples
    ///
    /// Holding at a waypoint for two turns of a 50 m orbit, or ten minutes at most:
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::Turn;
    /// use orientate::vehicle::path::{Loiter, LoiterLimit, Orbit};
    /// use orientate::{Guidance, GuidanceError, Mission, Progress, Sequencer, SwitchingRule, Waypoint};
    ///
    /// let center = Waypoint::builder(Vector2::new(0.0, 0.0), 5.0).hold_time(600.0).build()?;
    /// let next = Waypoint::new(Vector2::new(500.0, 0.0), 5.0)?;
    /// let mission = Mission::<Vector2<f64>, 4>::from_waypoints(&[center, next])?;
    /// let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius)?;
    /// let orbit = Orbit::new(*center.configuration(), 50.0, Turn::Positive)?;
    /// let mut loiter = Loiter::new(orbit, LoiterLimit::Turns(2.0))?;
    ///
    /// assert!(matches!(sequencer.update(&Vector2::zeros(), 1.0)?, Progress::Holding { index: 0, .. }));
    /// // Circling at 0.1 rad/s, as a path follower on the orbit would.
    /// for second in 1..200_u8 {
    ///     let bearing = 0.1 * f64::from(second);
    ///     let position = Vector2::new(bearing.cos(), bearing.sin()) * 50.0;
    ///     sequencer.update(&position, 1.0)?;
    ///     if loiter.update(&position, 1.0)?.complete {
    ///         assert!(sequencer.end_hold());
    ///         break;
    ///     }
    /// }
    /// assert!(matches!(sequencer.progress(), Some(Progress::Moving { index: 1, .. })));
    /// assert!(!sequencer.end_hold());
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn end_hold(&mut self) -> bool {
        let Some(Progress::Holding { index, waypoint, .. }) = self.progress else {
            return false;
        };
        self.progress = Some(self.after(index, waypoint));
        self.hold_timer_error = T::zero();
        true
    }

    /// Checks whether `configuration` has reached the waypoint at the end of the leg from `start`.
    ///
    /// ```math
    /// \lVert q - q_i \rVert \le r_i
    /// \quad \lor \quad
    /// \left( (q - q_i) \cdot (q_i - p_i) \ge 0 \right)
    /// ```
    ///
    /// The second test, past the plane through $q_i$ normal to the leg, applies only under
    /// [`SwitchingRule::AcceptanceRadiusOrLegPlane`].
    fn reached(&self, configuration: &C, start: &C, waypoint: &Waypoint<C>) -> Result<bool, GuidanceError> {
        Ok(waypoint.is_reached(configuration)?
            || (self.switching_rule == SwitchingRule::AcceptanceRadiusOrLegPlane
                && passed_leg_plane(configuration, start, waypoint.configuration())))
    }

    /// The progress once the waypoint at `index` has been reached and held: the next leg, or
    /// complete after the last waypoint.
    fn after(&self, index: usize, waypoint: Waypoint<C>) -> Progress<C> {
        let next_index = index.saturating_add(1);
        self.mission
            .waypoints()
            .get(next_index)
            .map_or(Progress::Complete { waypoint }, |next| Progress::Moving {
                index: next_index,
                start: *waypoint.configuration(),
                waypoint: *next,
            })
    }
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy, const CAP: usize> Guidance for Sequencer<C, CAP>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    type Scalar = T;
    type State = C;
    type Setpoint = Progress<C>;

    /// Advances the hold timer by $\Delta t_k$ (a compensated sum, so a long hold in `f32` neither
    /// drifts nor stalls), then makes every switch that the configuration and the hold times
    /// allow, and returns the progress. Each switch moves to a later
    /// waypoint, a hold, or the end, so the loop runs at most $2n + 1$ times. The progress is
    /// committed only once every check has passed.
    fn update(&mut self, configuration: &C, time_step: T) -> Result<Progress<C>, GuidanceError> {
        valid_configuration(configuration)?;
        let time_step = positive(time_step)?;
        let mut hold_timer_error = self.hold_timer_error;
        let mut progress = match self.progress {
            None => Progress::Moving {
                index: 0,
                start: *configuration,
                waypoint: self.first_waypoint,
            },
            Some(Progress::Holding {
                index,
                waypoint,
                elapsed,
            }) => {
                let (elapsed, rounding_error) = compensated_sum(elapsed, time_step, hold_timer_error);
                hold_timer_error = rounding_error;
                Progress::Holding {
                    index,
                    waypoint,
                    elapsed,
                }
            }
            Some(progress) => progress,
        };
        loop {
            progress = match progress {
                Progress::Moving { index, start, waypoint } if self.reached(configuration, &start, &waypoint)? => {
                    hold_timer_error = T::zero();
                    Progress::Holding {
                        index,
                        waypoint,
                        elapsed: T::zero(),
                    }
                }
                Progress::Holding {
                    index,
                    waypoint,
                    elapsed,
                } if elapsed >= waypoint.hold_time() => {
                    hold_timer_error = T::zero();
                    self.after(index, waypoint)
                }
                _ => break,
            };
        }
        self.hold_timer_error = hold_timer_error;
        self.progress = Some(progress);
        Ok(progress)
    }

    fn reset(&mut self) {
        self.progress = None;
        self.hold_timer_error = T::zero();
    }
}

/// Checks whether `configuration` is past the plane through `waypoint` normal to the leg from
/// `start`.
///
/// ```math
/// (q \boxminus q_i) \cdot \left( -(p_i \boxminus q_i) \right) \ge 0
/// ```
///
/// Both tangent vectors are at $q_i$; for a vector this is $(q - q_i) \cdot (q_i - p_i)$. Only
/// the sign matters. Each difference is taken directly, which is exact for subnormals, or
/// halved if it would overflow (see [`sign_safe_difference`]), and each is divided by its
/// largest component before the dot product, which then can't overflow either. A zero-length
/// leg has no plane, so nothing is past it.
fn passed_leg_plane<C: Configuration<Scalar = T>, T: RealField + Copy>(
    configuration: &C,
    start: &C,
    waypoint: &C,
) -> bool
where
    DefaultAllocator: Allocator<C::Dim>,
{
    let leg_back = sign_safe_difference(start, waypoint);
    let leg_scale = leg_back.amax();
    if leg_scale == T::zero() {
        return false;
    }
    let offset = sign_safe_difference(configuration, waypoint);
    let offset_scale = offset.amax();
    if offset_scale == T::zero() {
        return true;
    }
    offset.unscale(offset_scale).dot(&leg_back.unscale(leg_scale)) <= T::zero()
}

/// The difference $q \boxminus q_i$, or a positive multiple of it if that overflows.
///
/// ```math
/// q \boxminus q_i \quad \text{if finite, else} \quad m \boxminus q_i, \quad
/// m = q_i \boxplus \tfrac{1}{2} (q \boxminus q_i)
/// ```
///
/// The midpoint $m$ comes from [`Configuration::interpolate`]: for a vector,
/// $\tfrac{1}{2} q + \tfrac{1}{2} q_i$, which can't overflow for finite inputs, so
/// $m - q_i$ has the signs of $q - q_i$. The direct difference is exact for subnormals, where
/// halving first would round away their last bit.
fn sign_safe_difference<C: Configuration>(configuration: &C, base: &C) -> Tangent<C>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    let difference = configuration.boxminus(base);
    if difference.iter().all(ComplexField::is_finite) {
        difference
    } else {
        base.interpolate(configuration, constant::<C::Scalar>(0.5))
            .boxminus(base)
    }
}

#[cfg(test)]
mod tests {
    use super::{Mission, Progress, Sequencer, SwitchingRule, passed_leg_plane};
    use crate::{Guidance, GuidanceError, Waypoint};
    use nalgebra::{SVector, Vector2};

    /// Three corners of a 10 m square, each reached within 1 m.
    fn square(switching_rule: SwitchingRule) -> Sequencer<SVector<f64, 2>, 8> {
        let corners = [
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 10.0),
            Vector2::new(0.0, 10.0),
        ];
        let mut mission = Mission::new();
        for corner in corners {
            mission.push(Waypoint::new(corner, 1.0).unwrap()).unwrap();
        }
        Sequencer::new(mission, switching_rule).unwrap()
    }

    fn index(progress: Progress<SVector<f64, 2>>) -> Option<usize> {
        match progress {
            Progress::Moving { index, .. } | Progress::Holding { index, .. } => Some(index),
            Progress::Complete { .. } | Progress::Aborted { .. } => None,
        }
    }

    #[test]
    fn first_leg_starts_where_the_first_update_is_and_later_legs_at_waypoints() {
        let mut sequencer = square(SwitchingRule::AcceptanceRadius);
        assert_eq!(sequencer.progress(), None);
        let origin = Vector2::new(-3.0, 2.0);
        let first = sequencer.update(&origin, 0.1).unwrap();
        assert_eq!(
            first,
            Progress::Moving {
                index: 0,
                start: origin,
                waypoint: sequencer.mission().waypoints()[0],
            }
        );
        // Reached off-center: the next leg still starts at the waypoint itself.
        let second = sequencer.update(&Vector2::new(9.5, 0.5), 0.1).unwrap();
        assert_eq!(
            second,
            Progress::Moving {
                index: 1,
                start: Vector2::new(10.0, 0.0),
                waypoint: sequencer.mission().waypoints()[1],
            }
        );
        assert_eq!(sequencer.progress(), Some(second));
    }

    #[test]
    fn reached_on_the_radius_and_not_beyond() {
        let mut sequencer = square(SwitchingRule::AcceptanceRadius);
        sequencer.update(&Vector2::zeros(), 0.1).unwrap();
        let outside = sequencer.update(&Vector2::new(10.0, 1.001), 0.1).unwrap();
        assert_eq!(index(outside), Some(0));
        let boundary = sequencer.update(&Vector2::new(10.0, -1.0), 0.1).unwrap();
        assert_eq!(index(boundary), Some(1));
    }

    #[test]
    fn leg_plane_moves_on_after_a_wide_miss_only_when_asked() {
        // Leg 0 runs along +x to (10, 0): its plane is x = 10.
        for (rule, expected) in [
            (SwitchingRule::AcceptanceRadius, Some(0)),
            (SwitchingRule::AcceptanceRadiusOrLegPlane, Some(1)),
        ] {
            let mut sequencer = square(rule);
            sequencer.update(&Vector2::zeros(), 0.1).unwrap();
            let short = sequencer.update(&Vector2::new(9.9, 4.0), 0.1).unwrap();
            assert_eq!(index(short), Some(0), "{rule:?} switched before the plane");
            let past = sequencer.update(&Vector2::new(10.0, 4.0), 0.1).unwrap();
            assert_eq!(index(past), expected, "{rule:?}");
        }
    }

    #[test]
    fn holds_for_the_hold_time_from_the_update_that_reached_it() {
        let waypoints = [
            Waypoint::builder(Vector2::new(1.0, 0.0), 0.1)
                .hold_time(0.3)
                .build()
                .unwrap(),
            Waypoint::new(Vector2::new(2.0, 0.0), 0.1).unwrap(),
        ];
        let mission = Mission::<SVector<f64, 2>, 2>::from_waypoints(&waypoints).unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius).unwrap();
        sequencer.update(&Vector2::zeros(), 0.1).unwrap();
        let at = Vector2::new(1.0, 0.0);
        let reached = sequencer.update(&at, 0.1).unwrap();
        assert_eq!(
            reached,
            Progress::Holding {
                index: 0,
                waypoint: waypoints[0],
                elapsed: 0.0,
            }
        );
        // The hold counts time, not position: drifting off the waypoint doesn't restart it.
        let drifted = Vector2::new(1.5, 0.5);
        let held = sequencer.update(&drifted, 0.25).unwrap();
        assert_eq!(
            held,
            Progress::Holding {
                index: 0,
                waypoint: waypoints[0],
                elapsed: 0.25,
            }
        );
        let released = sequencer.update(&drifted, 0.05).unwrap();
        assert!(matches!(released, Progress::Moving { index: 1, .. }), "{released:?}");
    }

    #[test]
    fn waypoints_reached_together_pass_together_until_a_hold() {
        let waypoints = [
            Waypoint::new(Vector2::new(0.1, 0.0), 0.5).unwrap(),
            Waypoint::new(Vector2::new(0.2, 0.0), 0.5).unwrap(),
            Waypoint::builder(Vector2::new(0.3, 0.0), 0.5)
                .hold_time(1.0)
                .build()
                .unwrap(),
            Waypoint::new(Vector2::new(0.4, 0.0), 0.5).unwrap(),
        ];
        let mission = Mission::<SVector<f64, 2>, 4>::from_waypoints(&waypoints).unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius).unwrap();
        // Inside every radius at once: pass the first two, stop to hold at the third.
        let first = sequencer.update(&Vector2::zeros(), 0.1).unwrap();
        assert!(matches!(first, Progress::Holding { index: 2, elapsed, .. } if elapsed == 0.0));
        // The longest step finishes the hold and passes the last waypoint in the same update.
        let done = sequencer.update(&Vector2::zeros(), f64::MAX).unwrap();
        assert_eq!(done, Progress::Complete { waypoint: waypoints[3] });
        assert!(sequencer.is_complete());
    }

    #[test]
    fn complete_holds_the_last_waypoint() {
        let mut sequencer = square(SwitchingRule::AcceptanceRadius);
        sequencer.update(&Vector2::zeros(), 0.1).unwrap();
        for corner in sequencer.mission().waypoints().to_vec() {
            sequencer.update(corner.configuration(), 0.1).unwrap();
        }
        let last = sequencer.mission().waypoints()[2];
        assert_eq!(sequencer.progress(), Some(Progress::Complete { waypoint: last }));
        let far = sequencer.update(&Vector2::new(100.0, 100.0), 0.1).unwrap();
        assert_eq!(far, Progress::Complete { waypoint: last });
        assert_eq!(far.target(), &Vector2::new(0.0, 10.0));
    }

    #[test]
    fn abort_holds_until_reset_from_any_progress() {
        let mut sequencer = square(SwitchingRule::AcceptanceRadius);
        let held = Vector2::new(3.0, -1.0);
        sequencer.abort(&held).unwrap();
        assert_eq!(sequencer.progress(), Some(Progress::Aborted { configuration: held }));
        let progress = sequencer.update(&Vector2::new(10.0, 0.0), 0.1).unwrap();
        assert_eq!(progress, Progress::Aborted { configuration: held });
        assert_eq!(progress.target(), &held);
        assert!(!sequencer.is_complete());
        sequencer.reset();
        assert_eq!(sequencer, square(SwitchingRule::AcceptanceRadius));
        assert_eq!(index(sequencer.update(&Vector2::zeros(), 0.1).unwrap()), Some(0));
    }

    #[test]
    fn end_hold_moves_on_only_from_a_hold() {
        let held =
            |configuration: Vector2<f64>| Waypoint::builder(configuration, 1.0).hold_time(100.0).build().unwrap();
        let mission =
            Mission::<SVector<f64, 2>, 4>::from_waypoints(&[held(Vector2::zeros()), held(Vector2::new(10.0, 0.0))])
                .unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius).unwrap();
        // Before the first update there is nothing to end.
        assert!(!sequencer.end_hold());
        assert_eq!(sequencer.progress(), None);
        assert!(matches!(
            sequencer.update(&Vector2::zeros(), 0.1).unwrap(),
            Progress::Holding { index: 0, .. }
        ));
        sequencer.update(&Vector2::zeros(), 0.3).unwrap();
        assert!(sequencer.end_hold());
        assert_eq!(
            sequencer.progress(),
            Some(Progress::Moving {
                index: 1,
                start: Vector2::zeros(),
                waypoint: held(Vector2::new(10.0, 0.0)),
            })
        );
        // Moving: nothing changes.
        let moving = sequencer;
        assert!(!sequencer.end_hold());
        assert_eq!(sequencer, moving);
        // The next hold starts its timer afresh, and ending the last hold completes the mission.
        let progress = sequencer.update(&Vector2::new(10.0, 0.0), 0.1).unwrap();
        assert!(matches!(progress, Progress::Holding { index: 1, elapsed, .. } if elapsed == 0.0));
        assert!(sequencer.end_hold());
        assert!(sequencer.is_complete());
        assert!(!sequencer.end_hold());
        sequencer.abort(&Vector2::zeros()).unwrap();
        assert!(!sequencer.end_hold());
    }

    #[test]
    fn rejected_inputs_change_nothing() {
        let mut sequencer = square(SwitchingRule::AcceptanceRadiusOrLegPlane);
        let bad_updates = [
            (Vector2::new(f64::NAN, 0.0), 0.1, GuidanceError::NonFinite),
            (Vector2::new(0.0, f64::INFINITY), 0.1, GuidanceError::NonFinite),
            (Vector2::zeros(), f64::NAN, GuidanceError::NonFinite),
            (Vector2::zeros(), f64::INFINITY, GuidanceError::NonFinite),
            (Vector2::zeros(), 0.0, GuidanceError::InvalidParameter),
            (Vector2::zeros(), -0.1, GuidanceError::InvalidParameter),
        ];
        // Before the first update, while moving, while holding, once complete, once aborted.
        let waypoints = sequencer.mission().waypoints().to_vec();
        let mut holding = Mission::<SVector<f64, 2>, 8>::new();
        holding
            .push(Waypoint::builder(Vector2::zeros(), 1.0).hold_time(1.0).build().unwrap())
            .unwrap();
        let mut stages = vec![sequencer];
        sequencer.update(&Vector2::zeros(), 0.1).unwrap();
        stages.push(sequencer);
        let mut holder = Sequencer::new(holding, SwitchingRule::AcceptanceRadius).unwrap();
        holder.update(&Vector2::zeros(), 0.1).unwrap();
        stages.push(holder);
        for waypoint in &waypoints {
            sequencer.update(waypoint.configuration(), 0.1).unwrap();
        }
        stages.push(sequencer);
        sequencer.abort(&Vector2::new(1.0, 1.0)).unwrap();
        stages.push(sequencer);
        for mut stage in stages {
            let before = stage;
            for (configuration, time_step, expected) in bad_updates {
                assert_eq!(stage.update(&configuration, time_step), Err(expected));
                assert_eq!(stage, before);
            }
            assert_eq!(stage.abort(&Vector2::new(f64::NAN, 0.0)), Err(GuidanceError::NonFinite));
            assert_eq!(stage, before);
        }
    }

    #[test]
    fn abort_rejects_invalid_configuration_without_changing_sequencer() {
        use estimate::manifold::so3::{Right, So3};
        use nalgebra::{Quaternion, UnitQuaternion};

        let mission =
            Mission::<So3<f64, Right>, 2>::from_waypoints(&[Waypoint::new(So3::identity(), 0.1).unwrap()]).unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius).unwrap();
        sequencer.update(&So3::identity(), 0.1).unwrap();
        let before = sequencer;

        let stretched =
            So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(2.0, 0.0, 0.0, 0.0)));
        assert_eq!(sequencer.abort(&stretched), Err(GuidanceError::InvalidParameter));
        assert_eq!(sequencer, before);
    }

    #[test]
    fn a_zero_length_leg_is_reached_by_its_radius_alone() {
        let corner = Vector2::new(10.0, 0.0);
        let waypoints = [Waypoint::new(corner, 1.0).unwrap(), Waypoint::new(corner, 1.0).unwrap()];
        let mission = Mission::<SVector<f64, 2>, 2>::from_waypoints(&waypoints).unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane).unwrap();
        sequencer.update(&Vector2::zeros(), 0.1).unwrap();
        // Past the first leg's plane, far from the corner: leg 1 has no plane to pass.
        let wide = sequencer.update(&Vector2::new(10.5, 5.0), 0.1).unwrap();
        assert!(matches!(wide, Progress::Moving { index: 1, .. }), "{wide:?}");
        let near = sequencer.update(&Vector2::new(10.5, 0.5), 0.1).unwrap();
        assert!(matches!(near, Progress::Complete { .. }), "{near:?}");
    }

    #[test]
    fn leg_plane_test_cannot_overflow() {
        // The leg spans the whole f32 range: q_i - p_i overflows, and so would a plain dot product.
        let start = SVector::<f32, 2>::new(-3.0e38, -3.0e38);
        let waypoint = SVector::<f32, 2>::new(3.0e38, 3.0e38);
        // Offset (2e37, -1e37) from the waypoint: past the plane, since 2 - 1 > 0.
        assert!(passed_leg_plane(
            &SVector::<f32, 2>::new(3.2e38, 2.9e38),
            &start,
            &waypoint
        ));
        // Offset (1e37, -2e37): short of it.
        assert!(!passed_leg_plane(
            &SVector::<f32, 2>::new(3.1e38, 2.8e38),
            &start,
            &waypoint
        ));
        // Subnormal offsets and legs keep their signs.
        let tiny = f32::MIN_POSITIVE / 8.0;
        let origin = SVector::<f32, 2>::zeros();
        let along = SVector::<f32, 2>::new(tiny, 0.0);
        assert!(passed_leg_plane(&(along + along), &origin, &along));
        assert!(!passed_leg_plane(&origin, &origin, &along));
        assert!(passed_leg_plane(&along, &origin, &along));
        assert!(!passed_leg_plane(&along, &along, &along));
        // The smallest subnormals: a leg of one unit in the last place, from 3d to 4d, still has
        // a plane, and 3d is short of it.
        let unit = 5e-324_f64;
        let (start, waypoint) = (SVector::<f64, 1>::new(3.0 * unit), SVector::<f64, 1>::new(4.0 * unit));
        assert!(!passed_leg_plane(&start, &start, &waypoint));
        assert!(passed_leg_plane(&waypoint, &start, &waypoint));
        assert!(passed_leg_plane(&SVector::<f64, 1>::new(5.0 * unit), &start, &waypoint));
    }

    #[test]
    fn long_f32_hold_releases_on_time() {
        let waypoints = [
            Waypoint::builder(Vector2::new(1.0_f32, 0.0), 0.1)
                .hold_time(100.0)
                .build()
                .unwrap(),
            Waypoint::new(Vector2::new(2.0, 0.0), 0.1).unwrap(),
        ];
        let mission = Mission::<SVector<f32, 2>, 2>::from_waypoints(&waypoints).unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadius).unwrap();
        let at = Vector2::new(1.0, 0.0);
        assert!(matches!(
            sequencer.update(&at, 0.001).unwrap(),
            Progress::Holding { .. }
        ));
        let mut steps = 0_u32;
        while matches!(sequencer.update(&at, 0.001).unwrap(), Progress::Holding { .. }) {
            steps += 1;
            assert!(steps < 200_000, "never released");
        }
        // Released on the update that brings the hold to 100 s, within a step.
        assert!((99_999..=100_001).contains(&steps), "{steps}");
    }

    #[test]
    fn empty_missions_are_refused_and_full_ones_report_their_capacity() {
        assert_eq!(
            Sequencer::new(Mission::<SVector<f64, 2>, 4>::new(), SwitchingRule::AcceptanceRadius),
            Err(GuidanceError::InvalidParameter)
        );
        let waypoint = Waypoint::new(Vector2::new(1.0, 2.0), 0.5).unwrap();
        let mut mission = Mission::<SVector<f64, 2>, 2>::default();
        mission.push(waypoint).unwrap();
        mission.push(waypoint).unwrap();
        let full = mission;
        assert_eq!(
            mission.push(waypoint),
            Err(GuidanceError::CapacityExceeded { capacity: 2 })
        );
        assert_eq!(mission, full);
        assert_eq!((mission.len(), mission.capacity()), (2, 2));
        mission.clear();
        assert!(mission.is_empty());
        assert_eq!(mission, Mission::new());
        assert_eq!(
            Mission::<SVector<f64, 2>, 0>::from_waypoints(&[waypoint]),
            Err(GuidanceError::CapacityExceeded { capacity: 0 })
        );
    }

    #[test]
    fn works_in_f32() {
        let waypoints = [
            Waypoint::new(SVector::<f32, 6>::repeat(0.5), 0.01).unwrap(),
            Waypoint::builder(SVector::<f32, 6>::repeat(1.0), 0.01)
                .hold_time(0.5)
                .build()
                .unwrap(),
        ];
        let mission = Mission::<SVector<f32, 6>, 4>::from_waypoints(&waypoints).unwrap();
        let mut sequencer = Sequencer::new(mission, SwitchingRule::AcceptanceRadiusOrLegPlane).unwrap();
        assert_eq!(sequencer.switching_rule(), SwitchingRule::AcceptanceRadiusOrLegPlane);
        sequencer.update(&SVector::zeros(), 0.25).unwrap();
        sequencer.update(&SVector::repeat(0.6), 0.25).unwrap();
        sequencer.update(&SVector::repeat(1.2), 0.25).unwrap();
        assert!(!sequencer.is_complete());
        sequencer.update(&SVector::repeat(1.2), 0.25).unwrap();
        sequencer.update(&SVector::repeat(1.2), 0.25).unwrap();
        assert!(sequencer.is_complete());
    }
}
