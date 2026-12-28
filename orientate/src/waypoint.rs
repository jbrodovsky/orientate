//! Waypoints in any [`Configuration`] space.
//!
//! A [`Waypoint`] is a configuration $q_i$ to reach, with an acceptance radius $R > 0$, an
//! optional speed toward it (applied by the caller, never by a law here; see
//! [`Waypoint::speed`]) and an optional hold time once there. The configuration is whatever
//! the caller's space is: a local NED or ENU position (`Vector3`), a planar position
//! (`Vector2`), the joint angles of a robot arm (`Vector6`), or an orientation
//! ([`So3`](crate::configuration::So3), with $R$ in radians). Waypoints are uploaded by the
//! companion computer and only ever followed onboard; they are `Copy` plain data, checked once
//! when built.
//!
//! # Examples
//!
//! A joint-space waypoint for a 6-axis arm, held for half a second once reached:
//!
//! ```
//! use nalgebra::Vector6;
//! use orientate::{GuidanceError, Waypoint};
//!
//! let joints = Vector6::new(0.0, -0.5, 1.2, 0.0, 0.8, 0.0);
//! let waypoint = Waypoint::builder(joints, 0.01).hold_time(0.5).build()?;
//! assert!(waypoint.is_reached(&(joints + Vector6::repeat(0.001)))?);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, RealField};

use crate::GuidanceError;
use crate::configuration::Configuration;
use crate::validate::{non_negative, positive, valid_configuration};

/// A configuration to reach, with how close counts as reached.
///
/// # Invariant
///
/// The configuration is finite, the acceptance radius is finite and $> 0$, the speed (if set)
/// is finite and $> 0$, and the hold time is finite and $\ge 0$. With the `serde` feature, a
/// waypoint deserializes through [`WaypointBuilder::build`], so the invariant holds for data read
/// off a link too; `speed` may be omitted (`None`) and `hold_time` defaults to zero.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::{GuidanceError, Waypoint};
///
/// // North-east-down position in meters, reached within 2 m.
/// let waypoint = Waypoint::new(Vector3::new(100.0, 50.0, -20.0), 2.0)?;
/// assert_eq!(waypoint.acceptance_radius(), 2.0);
/// assert_eq!(waypoint.speed(), None);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(serialize = "C: serde::Serialize, C::Scalar: serde::Serialize"))
)]
pub struct Waypoint<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    configuration: C,
    acceptance_radius: C::Scalar,
    speed: Option<C::Scalar>,
    hold_time: C::Scalar,
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy> Waypoint<C>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Creates a waypoint with no speed and no hold time.
    ///
    /// # Arguments
    ///
    /// * `configuration` - The configuration to reach, $q_i$.
    /// * `acceptance_radius` - The radius $R > 0$ within which $q_i$ counts as reached, in
    ///   configuration units.
    ///
    /// # Returns
    ///
    /// The checked waypoint.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `configuration` or `acceptance_radius` contains a NaN or
    /// $\pm\infty$, and [`GuidanceError::InvalidParameter`] if `configuration` fails
    /// [`Configuration::is_valid`] or `acceptance_radius` is not $> 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// assert!(Waypoint::new(Vector2::new(1.0, 2.0), 0.5).is_ok());
    /// assert_eq!(Waypoint::new(Vector2::new(1.0, 2.0), 0.0), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(Waypoint::new(Vector2::new(f64::NAN, 2.0), 0.5), Err(GuidanceError::NonFinite));
    /// ```
    pub fn new(configuration: C, acceptance_radius: T) -> Result<Self, GuidanceError> {
        Self::builder(configuration, acceptance_radius).build()
    }

    /// Starts a builder for a waypoint with a speed or hold time.
    ///
    /// # Arguments
    ///
    /// * `configuration` - The configuration to reach, $q_i$.
    /// * `acceptance_radius` - The radius $R > 0$ within which $q_i$ counts as reached.
    ///
    /// # Returns
    ///
    /// A [`WaypointBuilder`]; nothing is checked until [`WaypointBuilder::build`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// let waypoint = Waypoint::builder(Vector2::new(5.0, 0.0), 1.0).speed(2.0).build()?;
    /// assert_eq!(waypoint.speed(), Some(2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn builder(configuration: C, acceptance_radius: T) -> WaypointBuilder<C> {
        WaypointBuilder {
            configuration,
            acceptance_radius,
            speed: None,
            hold_time: T::zero(),
        }
    }

    /// The configuration to reach.
    ///
    /// # Returns
    ///
    /// The configuration $q_i$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// let waypoint = Waypoint::new(Vector2::new(1.0, 2.0), 0.5)?;
    /// assert_eq!(waypoint.configuration(), &Vector2::new(1.0, 2.0));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn configuration(&self) -> &C {
        &self.configuration
    }

    /// The radius within which the waypoint counts as reached.
    ///
    /// # Returns
    ///
    /// The acceptance radius $R > 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// assert_eq!(Waypoint::new(Vector2::new(1.0, 2.0), 0.5)?.acceptance_radius(), 0.5);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn acceptance_radius(&self) -> T {
        self.acceptance_radius
    }

    /// The speed toward this waypoint, if one was set.
    ///
    /// No law in this crate reads it: the [`Sequencer`](crate::Sequencer) passes the waypoint
    /// through in [`Progress::Moving`](crate::Progress::Moving), the limited segments take their
    /// own per-axis limits, and the vehicle laws return a course only. The speed is the caller's
    /// to apply, read from the progress of the leg ending here and turned into a segment limit or
    /// a speed command (see the [`Sequencer`](crate::Sequencer) examples). It is a norm, not a
    /// per-axis limit: for a vector configuration, $\lVert \dot{q} \rVert$ in configuration units
    /// per second; for an orientation, $\lVert \dot{q} \rVert$ is the angular speed in rad/s
    /// along the geodesic.
    ///
    /// # Returns
    ///
    /// The speed $v > 0$ along the leg ending here, in configuration units per second, or `None`
    /// to let the guidance law choose.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// assert_eq!(Waypoint::new(Vector2::new(1.0, 2.0), 0.5)?.speed(), None);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn speed(&self) -> Option<T> {
        self.speed
    }

    /// How long to hold at this waypoint once reached.
    ///
    /// # Returns
    ///
    /// The hold time $t_h \ge 0$ in seconds; zero means move on at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// assert_eq!(Waypoint::new(Vector2::new(1.0, 2.0), 0.5)?.hold_time(), 0.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn hold_time(&self) -> T {
        self.hold_time
    }

    /// Checks whether a configuration is within the acceptance radius.
    ///
    /// ```math
    /// \frac{\lVert q \boxminus q_i \rVert}{R} \le 1
    /// ```
    ///
    /// The norm is the Euclidean norm of the tangent vector: the distance for a vector, the
    /// angle in radians for a rotation. For mixed units (radians and meters on one arm), scale the axes
    /// before building waypoints. Dividing by $R$ before the norm means the squared norm can only
    /// overflow when $q$ is already outside the radius, so the answer is right for every finite
    /// input.
    ///
    /// # Arguments
    ///
    /// * `configuration` - The current configuration $q$.
    ///
    /// # Returns
    ///
    /// `true` if $q$ is within $R$ of $q_i$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `configuration` contains a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if it fails [`Configuration::is_valid`].
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// let waypoint = Waypoint::new(Vector2::new(0.0, 0.0), 1.0)?;
    /// assert!(waypoint.is_reached(&Vector2::new(0.6, 0.8))?);
    /// assert!(!waypoint.is_reached(&Vector2::new(1.0, 0.1))?);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn is_reached(&self, configuration: &C) -> Result<bool, GuidanceError> {
        valid_configuration(configuration)?;
        let offset = configuration.boxminus(&self.configuration);
        Ok(offset.unscale(self.acceptance_radius).norm() <= T::one())
    }

    /// The filler for unused storage slots: the origin with a unit radius, never exposed.
    pub(crate) fn placeholder() -> Self {
        Self {
            configuration: C::origin(),
            acceptance_radius: T::one(),
            speed: None,
            hold_time: T::zero(),
        }
    }
}

/// Builds a [`Waypoint`] with optional speed and hold time.
///
/// Created by [`Waypoint::builder`]. Values are checked by [`WaypointBuilder::build`].
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use orientate::{GuidanceError, Waypoint};
///
/// let waypoint = Waypoint::builder(Vector3::new(0.0, 0.0, -10.0), 1.0)
///     .speed(5.0)
///     .hold_time(30.0)
///     .build()?;
/// assert_eq!(waypoint.hold_time(), 30.0);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaypointBuilder<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    configuration: C,
    acceptance_radius: C::Scalar,
    speed: Option<C::Scalar>,
    hold_time: C::Scalar,
}

impl<C: Configuration<Scalar = T>, T: RealField + Copy> WaypointBuilder<C>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    /// Sets the speed toward the waypoint.
    ///
    /// Stored and serialized, but no law in this crate reads it; the caller applies it from the
    /// leg's [`Progress::Moving`](crate::Progress::Moving) (see [`Waypoint::speed`]).
    ///
    /// # Arguments
    ///
    /// * `speed` - The speed $v > 0$ along the leg, in configuration units per second: a norm
    ///   $\lVert \dot{q} \rVert$ (rad/s along the geodesic for an orientation), not a per-axis
    ///   limit.
    ///
    /// # Returns
    ///
    /// The builder.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// let waypoint = Waypoint::builder(Vector1::new(1.0), 0.1).speed(0.5).build()?;
    /// assert_eq!(waypoint.speed(), Some(0.5));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    #[must_use]
    pub const fn speed(mut self, speed: T) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Sets how long to hold at the waypoint once reached.
    ///
    /// # Arguments
    ///
    /// * `hold_time` - The hold time $t_h \ge 0$, in seconds.
    ///
    /// # Returns
    ///
    /// The builder.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// let waypoint = Waypoint::builder(Vector1::new(1.0), 0.1).hold_time(2.0).build()?;
    /// assert_eq!(waypoint.hold_time(), 2.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    #[must_use]
    pub const fn hold_time(mut self, hold_time: T) -> Self {
        self.hold_time = hold_time;
        self
    }

    /// Checks every value and builds the waypoint.
    ///
    /// # Returns
    ///
    /// The checked [`Waypoint`].
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any value is a NaN or $\pm\infty$, and
    /// [`GuidanceError::InvalidParameter`] if the configuration fails
    /// [`Configuration::is_valid`], the acceptance radius or speed is not $> 0$, or the hold time
    /// is $< 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector1;
    /// use orientate::{GuidanceError, Waypoint};
    ///
    /// let builder = Waypoint::builder(Vector1::new(1.0), 0.1);
    /// assert_eq!(builder.speed(-1.0).build(), Err(GuidanceError::InvalidParameter));
    /// assert_eq!(builder.hold_time(f64::NAN).build(), Err(GuidanceError::NonFinite));
    /// ```
    pub fn build(self) -> Result<Waypoint<C>, GuidanceError> {
        valid_configuration(&self.configuration)?;
        Ok(Waypoint {
            configuration: self.configuration,
            acceptance_radius: positive(self.acceptance_radius)?,
            speed: self.speed.map(positive).transpose()?,
            hold_time: non_negative(self.hold_time)?,
        })
    }
}

/// Builds the waypoint, as [`WaypointBuilder::build`].
impl<C: Configuration<Scalar = T>, T: RealField + Copy> TryFrom<WaypointBuilder<C>> for Waypoint<C>
where
    DefaultAllocator: Allocator<C::Dim>,
{
    type Error = GuidanceError;

    fn try_from(builder: WaypointBuilder<C>) -> Result<Self, GuidanceError> {
        builder.build()
    }
}

/// A waypoint as read off a link, before [`WaypointBuilder::build`] checks it.
///
/// Private, so the unchecked form is not public API. An unknown field is an error rather than
/// ignored, so a misspelled `hold_time` can't silently become a zero hold.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(rename = "Waypoint", deny_unknown_fields)]
#[serde(bound(deserialize = "C: serde::Deserialize<'de>, C::Scalar: serde::Deserialize<'de>"))]
struct WaypointWire<C: Configuration>
where
    C::Scalar: Copy,
    DefaultAllocator: Allocator<C::Dim>,
{
    configuration: C,
    acceptance_radius: C::Scalar,
    // A missing `Option` field reads as `None` without `#[serde(default)]`, which would add a
    // `T: Default` bound.
    speed: Option<C::Scalar>,
    #[serde(default = "zero_hold_time")]
    hold_time: C::Scalar,
}

/// The hold time of a waypoint read without one: move on at once.
#[cfg(feature = "serde")]
fn zero_hold_time<T: RealField + Copy>() -> T {
    T::zero()
}

/// Reads a waypoint and checks it with [`WaypointBuilder::build`].
#[cfg(feature = "serde")]
impl<'de, C> serde::Deserialize<'de> for Waypoint<C>
where
    C: Configuration + serde::Deserialize<'de>,
    C::Scalar: Copy + serde::Deserialize<'de>,
    DefaultAllocator: Allocator<C::Dim>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = WaypointWire::<C>::deserialize(deserializer)?;
        WaypointBuilder {
            configuration: wire.configuration,
            acceptance_radius: wire.acceptance_radius,
            speed: wire.speed,
            hold_time: wire.hold_time,
        }
        .build()
        .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::Waypoint;
    use crate::GuidanceError;
    use estimate::manifold::so2::So2;
    use estimate::manifold::so3::{Right, So3};
    use nalgebra::{Quaternion, SVector, UnitQuaternion, Vector2, Vector3};

    #[test]
    fn builder_sets_every_field() {
        let waypoint = Waypoint::builder(SVector::<f32, 7>::repeat(0.1_f32), 0.01)
            .speed(0.5)
            .hold_time(1.0)
            .build()
            .unwrap();
        assert_eq!(waypoint.configuration(), &SVector::<f32, 7>::repeat(0.1));
        assert_eq!(waypoint.acceptance_radius(), 0.01);
        assert_eq!(waypoint.speed(), Some(0.5));
        assert_eq!(waypoint.hold_time(), 1.0);
    }

    #[test]
    fn rejects_bad_values() {
        let origin = Vector2::new(0.0, 0.0);
        let cases = [
            (
                Waypoint::new(Vector2::new(0.0, f64::INFINITY), 1.0),
                GuidanceError::NonFinite,
            ),
            (Waypoint::new(origin, -1.0), GuidanceError::InvalidParameter),
            (Waypoint::new(origin, f64::NAN), GuidanceError::NonFinite),
            (
                Waypoint::builder(origin, 1.0).speed(0.0).build(),
                GuidanceError::InvalidParameter,
            ),
            (
                Waypoint::builder(origin, 1.0).speed(f64::NAN).build(),
                GuidanceError::NonFinite,
            ),
            (
                Waypoint::builder(origin, 1.0).hold_time(-1.0).build(),
                GuidanceError::InvalidParameter,
            ),
        ];
        for (result, expected) in cases {
            assert_eq!(result, Err(expected));
        }
    }

    #[test]
    fn try_from_builder_checks_like_build() {
        let builder = Waypoint::builder(Vector2::new(1.0, 2.0), 0.5).speed(1.0);
        assert_eq!(Waypoint::try_from(builder), builder.build());
        let bad = Waypoint::builder(Vector2::new(1.0, 2.0), -0.5);
        assert_eq!(Waypoint::try_from(bad), Err(GuidanceError::InvalidParameter));
    }

    #[test]
    fn reached_on_the_boundary_not_beyond() {
        let waypoint = Waypoint::new(Vector2::new(1.0, 1.0), 1.0).unwrap();
        assert_eq!(waypoint.is_reached(&Vector2::new(2.0, 1.0)), Ok(true));
        assert_eq!(waypoint.is_reached(&Vector2::new(2.001, 1.0)), Ok(false));
        let large = Waypoint::new(SVector::<f32, 3>::zeros(), 1e21).unwrap();
        assert_eq!(large.is_reached(&SVector::<f32, 3>::new(1e20, 0.0, 0.0)), Ok(true));
        assert_eq!(large.is_reached(&SVector::<f32, 3>::new(1e22, 0.0, 0.0)), Ok(false));
        let far = Waypoint::new(SVector::<f32, 3>::repeat(-3e38), 1.0).unwrap();
        assert_eq!(far.is_reached(&SVector::<f32, 3>::repeat(3e38)), Ok(false));
        assert_eq!(
            waypoint.is_reached(&Vector2::new(f64::NAN, 1.0)),
            Err(GuidanceError::NonFinite)
        );
    }

    #[test]
    fn orientations_are_reached_within_an_angle() {
        let level: So3<f64, Right> = So3::identity();
        let waypoint = Waypoint::new(level, 0.1).unwrap();
        assert_eq!(
            waypoint.is_reached(&So3::from_axis_radians(&Vector3::z_axis(), 0.099)),
            Ok(true)
        );
        assert_eq!(
            waypoint.is_reached(&So3::from_axis_radians(&Vector3::z_axis(), 0.101)),
            Ok(false)
        );
        let negated = So3::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::from_vector(
            -level.unit_quaternion().coords,
        )));
        assert_eq!(waypoint.is_reached(&negated), Ok(true));
        let stretched =
            So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(2.0, 0.0, 0.0, 0.0)));
        assert_eq!(waypoint.is_reached(&stretched), Err(GuidanceError::InvalidParameter));
        assert_eq!(Waypoint::new(stretched, 0.1), Err(GuidanceError::InvalidParameter));

        // Planar headings wrap across +/- pi.
        let heading = Waypoint::new(So2::from_radians(core::f64::consts::PI - 0.05), 0.1).unwrap();
        assert_eq!(
            heading.is_reached(&So2::from_radians(-core::f64::consts::PI + 0.04)),
            Ok(true)
        );
        assert_eq!(
            heading.is_reached(&So2::from_radians(-core::f64::consts::PI + 0.1)),
            Ok(false)
        );
    }
}
