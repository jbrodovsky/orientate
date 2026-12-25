//! Dubins paths: shortest curvature-bounded curves between planar poses.
//!
//! A [`DubinsPath`] connects two planar poses [`Pose2`] with a sequence of at most three
//! segments — circular arcs of minimum turn radius $\rho$ and straight lines — that achieves
//! the shortest length while respecting the curvature bound $|\kappa| \le 1 / \rho$
//! (Dubins, 1957; Shkel and Lumelsky, 2001).
//!
//! Because `orientate` carries no NED/ENU frame tag (docs/design.md, decision 24), words use
//! the frame-neutral [`Turn`] convention: `P` is [`Turn::Positive`] and
//! `N` is [`Turn::Negative`], with `S` for a straight segment.
//!
//! | [`DubinsWord`] | Short | ENU (CCW positive) | NED (CW positive) |
//! |---|---|---|---|
//! | `PositiveStraightPositive` | `PSP` | `LSL` | `RSR` |
//! | `NegativeStraightNegative` | `NSN` | `RSR` | `LSL` |
//! | `PositiveStraightNegative` | `PSN` | `LSR` | `RSL` |
//! | `NegativeStraightPositive` | `NSP` | `RSL` | `LSR` |
//! | `NegativePositiveNegative` | `NPN` | `RLR` | `LRL` |
//! | `PositiveNegativePositive` | `PNP` | `LRL` | `RLR` |
//!
//! [`DubinsPath`] implements [`Path`], so every path-following law
//! ([`LineOfSight`](crate::vehicle::path::LineOfSight),
//! [`IntegralLineOfSight`](crate::vehicle::path::IntegralLineOfSight),
//! [`PurePursuit`](crate::vehicle::path::PurePursuit),
//! [`VectorField`](crate::vehicle::path::VectorField)) can follow it directly.
//!
//! # Examples
//!
//! Plan the shortest Dubins path between two poses and sample its midpoint:
//!
//! ```
//! use nalgebra::Vector2;
//! use orientate::GuidanceError;
//! use orientate::vehicle::dubins::{DubinsPath, Pose2};
//!
//! let start = Pose2::new(Vector2::zeros(), 0.0);
//! let goal = Pose2::new(Vector2::new(100.0, 0.0), 0.0);
//! let path = DubinsPath::<f64>::shortest(start, goal, 20.0)?;
//! assert!((path.length() - 100.0).abs() < 1e-12);
//! let (mid, curvature) = path.sample(50.0)?;
//! assert!((mid.position - Vector2::new(50.0, 0.0)).norm() < 1e-12);
//! assert_eq!(curvature, 0.0);
//! # Ok::<(), GuidanceError>(())
//! ```

use nalgebra::{ComplexField, RealField, Vector2};

use crate::GuidanceError;
use crate::time_scaling::constant;
use crate::validate::{finite, finite_vector, positive};
use crate::vehicle::path::{Path, PathPoint};
use crate::vehicle::{Turn, wrap_angle};

/// A planar pose: position and course angle.
///
/// Plain data, like [`VehicleState`](crate::vehicle::VehicleState). The course $\chi$ is
/// measured from the first axis toward the second (see [`crate::vehicle`]).
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::vehicle::dubins::Pose2;
///
/// let pose = Pose2::new(Vector2::new(10.0, -5.0), 0.5);
/// assert!(pose.is_finite());
/// assert_eq!(pose.position.x, 10.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Pose2<T: RealField + Copy> {
    /// The position $p$ in the plane.
    pub position: Vector2<T>,
    /// The course angle $\chi$, in radians.
    pub course: T,
}

impl<T: RealField + Copy> Pose2<T> {
    /// Creates a planar pose.
    ///
    /// # Arguments
    ///
    /// * `position` - The position $p$.
    /// * `course` - The course angle $\chi$, in radians.
    ///
    /// # Returns
    ///
    /// The pose, unchecked. Use [`Pose2::is_finite`] if inputs are untrusted.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::dubins::Pose2;
    ///
    /// let pose = Pose2::new(Vector2::zeros(), 1.0_f32);
    /// assert_eq!(pose.course, 1.0);
    /// ```
    pub const fn new(position: Vector2<T>, course: T) -> Self {
        Self { position, course }
    }

    /// Checks that position and course are finite.
    ///
    /// # Returns
    ///
    /// `true` if no component is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::vehicle::dubins::Pose2;
    ///
    /// assert!(!Pose2::new(Vector2::zeros(), f64::NAN).is_finite());
    /// ```
    pub fn is_finite(&self) -> bool {
        self.position.iter().all(ComplexField::is_finite) && self.course.is_finite()
    }
}

/// One of the six canonical Dubins maneuver families, named with frame-neutral [`Turn`] signs.
///
/// See the [module docs](self) for the mapping to classical `L`/`R` notation in ENU and NED.
///
/// # Examples
///
/// ```
/// use orientate::vehicle::dubins::DubinsWord;
///
/// assert_eq!(DubinsWord::ALL.len(), 6);
/// assert_ne!(DubinsWord::PositiveStraightPositive, DubinsWord::NegativeStraightNegative);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DubinsWord {
    /// Positive turn, straight, positive turn (`PSP`).
    PositiveStraightPositive,
    /// Negative turn, straight, negative turn (`NSN`).
    NegativeStraightNegative,
    /// Positive turn, straight, negative turn (`PSN`).
    PositiveStraightNegative,
    /// Negative turn, straight, positive turn (`NSP`).
    NegativeStraightPositive,
    /// Negative turn, positive turn, negative turn (`NPN`).
    NegativePositiveNegative,
    /// Positive turn, negative turn, positive turn (`PNP`).
    PositiveNegativePositive,
}

impl DubinsWord {
    /// All six candidate Dubins words.
    pub const ALL: [Self; 6] = [
        Self::PositiveStraightPositive,
        Self::NegativeStraightNegative,
        Self::PositiveStraightNegative,
        Self::NegativeStraightPositive,
        Self::NegativePositiveNegative,
        Self::PositiveNegativePositive,
    ];

    /// The segment kinds (turn or straight) in order.
    const fn kinds(self) -> [SegmentKind; 3] {
        match self {
            Self::PositiveStraightPositive => [
                SegmentKind::Arc(Turn::Positive),
                SegmentKind::Straight,
                SegmentKind::Arc(Turn::Positive),
            ],
            Self::NegativeStraightNegative => [
                SegmentKind::Arc(Turn::Negative),
                SegmentKind::Straight,
                SegmentKind::Arc(Turn::Negative),
            ],
            Self::PositiveStraightNegative => [
                SegmentKind::Arc(Turn::Positive),
                SegmentKind::Straight,
                SegmentKind::Arc(Turn::Negative),
            ],
            Self::NegativeStraightPositive => [
                SegmentKind::Arc(Turn::Negative),
                SegmentKind::Straight,
                SegmentKind::Arc(Turn::Positive),
            ],
            Self::NegativePositiveNegative => [
                SegmentKind::Arc(Turn::Negative),
                SegmentKind::Arc(Turn::Positive),
                SegmentKind::Arc(Turn::Negative),
            ],
            Self::PositiveNegativePositive => [
                SegmentKind::Arc(Turn::Positive),
                SegmentKind::Arc(Turn::Negative),
                SegmentKind::Arc(Turn::Positive),
            ],
        }
    }
}

/// Internal tag for a Dubins segment kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    Arc(Turn),
    Straight,
}

/// One segment of a concrete [`DubinsPath`]: a circular arc or a straight line.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::dubins::{DubinsPath, DubinsSegment, Pose2};
///
/// let path = DubinsPath::shortest(
///     Pose2::new(Vector2::zeros(), 0.0),
///     Pose2::new(Vector2::new(50.0, 0.0), 0.0),
///     10.0,
/// )?;
/// assert!(matches!(path.segments()[1], DubinsSegment::Straight { .. }));
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DubinsSegment<T: RealField + Copy> {
    /// A circular arc of constant radius and signed curvature.
    Arc {
        /// The circle center.
        center: Vector2<T>,
        /// The turn radius $\rho > 0$.
        radius: T,
        /// The turn direction.
        turn: Turn,
        /// The starting polar angle from `center`, in radians.
        start_angle: T,
        /// The signed angular sweep, in radians.
        ///
        /// Positive for [`Turn::Positive`] and negative for [`Turn::Negative`].
        sweep: T,
        /// The start course of the arc, in radians.
        start_course: T,
    },
    /// A finite straight line segment.
    Straight {
        /// The start point.
        start: Vector2<T>,
        /// The end point.
        end: Vector2<T>,
        /// The unit tangent vector along the segment.
        tangent: Vector2<T>,
        /// The segment length $\ge 0$.
        length: T,
    },
}

impl<T: RealField + Copy> DubinsSegment<T> {
    /// The arc length of this segment.
    ///
    /// # Returns
    ///
    /// The length $\ge 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let path = DubinsPath::shortest(
    ///     Pose2::new(Vector2::zeros(), 0.0),
    ///     Pose2::new(Vector2::new(40.0, 0.0), 0.0),
    ///     10.0,
    /// )?;
    /// let sum: f64 = path.segments().iter().map(|segment| segment.length()).sum();
    /// assert!((sum - 40.0).abs() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn length(&self) -> T {
        match self {
            Self::Arc { radius, sweep, .. } => *radius * sweep.abs(),
            Self::Straight { length, .. } => *length,
        }
    }

    /// Whether every stored quantity is finite.
    fn is_finite(&self) -> bool {
        match self {
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
                start_course,
                ..
            } => {
                center.iter().all(ComplexField::is_finite)
                    && [*radius, *start_angle, *sweep, *start_course]
                        .iter()
                        .all(ComplexField::is_finite)
            }
            Self::Straight {
                start,
                end,
                tangent,
                length,
            } => {
                [start, end, tangent]
                    .iter()
                    .all(|vector| vector.iter().all(ComplexField::is_finite))
                    && length.is_finite()
            }
        }
    }

    /// Evaluates the pose and signed curvature at distance `along` from the segment start.
    fn sample_at(&self, along: T) -> (Pose2<T>, T) {
        match self {
            Self::Arc {
                center,
                radius,
                turn,
                start_angle,
                sweep,
                start_course,
            } => {
                let sign = turn.sign::<T>();
                let clamped = along.clamp(T::zero(), *radius * sweep.abs());
                let delta_angle = sign * (clamped / *radius);
                let angle = *start_angle + delta_angle;
                let position = *center + Vector2::new(angle.cos(), angle.sin()) * *radius;
                let course = wrap_angle(*start_course + delta_angle);
                (Pose2::new(position, course), sign / *radius)
            }
            Self::Straight {
                start, tangent, length, ..
            } => {
                let clamped = along.clamp(T::zero(), *length);
                let position = *start + *tangent * clamped;
                let course = wrap_angle(tangent.y.atan2(tangent.x));
                (Pose2::new(position, course), T::zero())
            }
        }
    }

    /// Projects `position` onto this bounded segment and returns the path point and its
    /// distance.
    fn project_point(&self, position: &Vector2<T>) -> Result<(PathPoint<T>, T), GuidanceError> {
        match self {
            Self::Arc {
                center,
                radius,
                turn,
                start_angle,
                sweep,
                ..
            } => {
                let sign = turn.sign::<T>();
                let offset = position - center;
                finite_vector(&offset)?;
                let radial_angle = if offset.amax() == T::zero() {
                    *start_angle
                } else {
                    offset.y.atan2(offset.x)
                };
                let delta = positive_sweep_offset(radial_angle - *start_angle, *turn);
                let max_delta = sweep.abs();
                let clamped_delta = if delta <= max_delta {
                    delta
                } else {
                    // Pick the closer endpoint by comparing angular distance to 0 and max_delta.
                    let dist_to_end = delta - max_delta;
                    let dist_to_start = T::two_pi() - delta;
                    if dist_to_start < dist_to_end {
                        T::zero()
                    } else {
                        max_delta
                    }
                };
                let angle = *start_angle + sign * clamped_delta;
                let radial = Vector2::new(angle.cos(), angle.sin());
                let point = *center + radial * *radius;
                let tangent = Vector2::new(-radial.y, radial.x) * sign;
                let diff = position - point;
                finite_vector(&diff)?;
                let distance = finite(diff.x.hypot(diff.y))?;
                let path_point = PathPoint::new(point, tangent, sign / *radius)?;
                Ok((path_point, distance))
            }
            Self::Straight {
                start, tangent, length, ..
            } => {
                let along = (position - start).dot(tangent).clamp(T::zero(), *length);
                let point = *start + *tangent * along;
                let diff = position - point;
                finite_vector(&diff)?;
                let distance = finite(diff.x.hypot(diff.y))?;
                let path_point = PathPoint::new(point, *tangent, T::zero())?;
                Ok((path_point, distance))
            }
        }
    }
}

/// The shortest curvature-bounded planar path between two poses.
///
/// Built with [`DubinsPath::shortest`] or [`DubinsPath::with_word`]. Fixed-size, `Copy` and
/// allocation-free; implements [`Path`] for direct use with all path-following laws.
///
/// # Examples
///
/// ```
/// use core::f64::consts::PI;
/// use nalgebra::Vector2;
/// use orientate::GuidanceError;
/// use orientate::vehicle::dubins::{DubinsPath, Pose2};
/// use orientate::vehicle::path::Path;
///
/// let start = Pose2::new(Vector2::zeros(), 0.0);
/// let goal = Pose2::new(Vector2::new(0.0, 40.0), PI);
/// let path = DubinsPath::shortest(start, goal, 20.0)?;
/// assert!((path.length() - 20.0 * PI).abs() < 1e-12);
/// let projected = path.project(&Vector2::new(20.0, 20.0))?;
/// assert!((projected.point() - Vector2::new(20.0, 20.0)).norm() < 1e-12);
/// # Ok::<(), GuidanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DubinsPath<T: RealField + Copy> {
    start: Pose2<T>,
    goal: Pose2<T>,
    min_turn_radius: T,
    word: DubinsWord,
    segments: [DubinsSegment<T>; 3],
    length: T,
}

impl<T: RealField + Copy> DubinsPath<T> {
    /// Computes the shortest Dubins path between two poses.
    ///
    /// Evaluates all six candidate words in canonical unit-radius coordinates (Shkel and
    /// Lumelsky, 2001) and selects the shortest feasible curve.
    ///
    /// # Arguments
    ///
    /// * `start` - The initial pose $(p_0, \chi_0)$.
    /// * `goal` - The final pose $(p_f, \chi_f)$.
    /// * `min_turn_radius` - The minimum turn radius $\rho > 0$.
    ///
    /// # Returns
    ///
    /// The shortest feasible [`DubinsPath`].
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input or intermediate overflows or contains a NaN or
    /// $\pm\infty$, and [`GuidanceError::InvalidParameter`] if `min_turn_radius` is not $> 0$ or
    /// its curvature $1 / \rho$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let pose = Pose2::new(Vector2::zeros(), 0.0);
    /// assert_eq!(DubinsPath::shortest(pose, pose, 0.0), Err(GuidanceError::InvalidParameter));
    /// let zero_path = DubinsPath::shortest(pose, pose, 10.0)?;
    /// assert!(zero_path.length() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn shortest(start: Pose2<T>, goal: Pose2<T>, min_turn_radius: T) -> Result<Self, GuidanceError> {
        let params = CanonicalProblem::new(start, goal, min_turn_radius)?;
        let mut best: Option<(DubinsWord, [T; 3], T)> = None;
        for word in DubinsWord::ALL {
            if let Some(lengths) = params.solve(word) {
                let total = lengths[0] + lengths[1] + lengths[2];
                if total.is_finite() && best.is_none_or(|(_, _, best_total)| total < best_total) {
                    best = Some((word, lengths, total));
                }
            }
        }
        let Some((word, norm_lengths, _)) = best else {
            return Err(GuidanceError::NonFinite);
        };
        Self::from_solution(start, goal, params.radius, word, norm_lengths)
    }

    /// Computes a Dubins path of a specific word, if geometrically feasible.
    ///
    /// # Arguments
    ///
    /// * `start` - The initial pose $(p_0, \chi_0)$.
    /// * `goal` - The final pose $(p_f, \chi_f)$.
    /// * `min_turn_radius` - The minimum turn radius $\rho > 0$.
    /// * `word` - The required maneuver word.
    ///
    /// # Returns
    ///
    /// `Ok(Some(path))` if the word is feasible (for example, `NPN` and `PNP` require the
    /// normalized endpoint distance $d \le 4$), or `Ok(None)` if it is infeasible.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if any input or intermediate overflows or contains a NaN or
    /// $\pm\infty$, and [`GuidanceError::InvalidParameter`] if `min_turn_radius` is not $> 0$ or
    /// its curvature $1 / \rho$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, DubinsWord, Pose2};
    ///
    /// // Far apart (d = 10 > 4), so turn-turn-turn words are infeasible.
    /// let far = DubinsPath::with_word(
    ///     Pose2::new(Vector2::zeros(), 0.0),
    ///     Pose2::new(Vector2::new(100.0, 0.0), 0.0),
    ///     10.0,
    ///     DubinsWord::PositiveNegativePositive,
    /// )?;
    /// assert_eq!(far, None);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn with_word(
        start: Pose2<T>,
        goal: Pose2<T>,
        min_turn_radius: T,
        word: DubinsWord,
    ) -> Result<Option<Self>, GuidanceError> {
        let params = CanonicalProblem::new(start, goal, min_turn_radius)?;
        let Some(norm_lengths) = params.solve(word) else {
            return Ok(None);
        };
        Self::from_solution(start, goal, params.radius, word, norm_lengths).map(Some)
    }

    /// Builds concrete segments from normalized segment lengths `[t, p, q]`.
    fn from_solution(
        start: Pose2<T>,
        goal: Pose2<T>,
        radius: T,
        word: DubinsWord,
        norm_lengths: [T; 3],
    ) -> Result<Self, GuidanceError> {
        let total_length = (norm_lengths[0] + norm_lengths[1] + norm_lengths[2]) * radius;
        if !total_length.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let kinds = word.kinds();
        let mut cursor = Pose2::new(start.position, wrap_angle(start.course));
        let mut built = [DubinsSegment::Straight {
            start: start.position,
            end: start.position,
            tangent: Vector2::new(cursor.course.cos(), cursor.course.sin()),
            length: T::zero(),
        }; 3];
        for ((slot, kind), norm_len) in built.iter_mut().zip(kinds).zip(norm_lengths) {
            let segment = match kind {
                SegmentKind::Arc(turn) => {
                    let sign = turn.sign::<T>();
                    let normal = Vector2::new(-cursor.course.sin(), cursor.course.cos()) * sign;
                    let center = cursor.position + normal * radius;
                    let offset = cursor.position - center;
                    let start_angle = offset.y.atan2(offset.x);
                    let (sweep, end_position) = if norm_len == T::zero() {
                        (T::zero(), cursor.position)
                    } else {
                        let sweep = sign * norm_len;
                        let end_angle = start_angle + sweep;
                        (sweep, center + Vector2::new(end_angle.cos(), end_angle.sin()) * radius)
                    };
                    let start_course = cursor.course;
                    cursor = Pose2::new(end_position, wrap_angle(start_course + sweep));
                    DubinsSegment::Arc {
                        center,
                        radius,
                        turn,
                        start_angle,
                        sweep,
                        start_course,
                    }
                }
                SegmentKind::Straight => {
                    let length = norm_len * radius;
                    let tangent = Vector2::new(cursor.course.cos(), cursor.course.sin());
                    let end = cursor.position + tangent * length;
                    let seg = DubinsSegment::Straight {
                        start: cursor.position,
                        end,
                        tangent,
                        length,
                    };
                    cursor = Pose2::new(end, cursor.course);
                    seg
                }
            };
            if !segment.is_finite() || !cursor.is_finite() {
                return Err(GuidanceError::NonFinite);
            }
            *slot = segment;
        }
        Ok(Self {
            start: Pose2::new(start.position, wrap_angle(start.course)),
            goal: Pose2::new(goal.position, wrap_angle(goal.course)),
            min_turn_radius: radius,
            word,
            segments: built,
            length: total_length,
        })
    }

    /// The start pose.
    ///
    /// # Returns
    ///
    /// The start pose, with course wrapped into $(-\pi, \pi]$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let start = Pose2::new(Vector2::new(1.0, 2.0), 0.5);
    /// let path = DubinsPath::shortest(start, Pose2::new(Vector2::new(20.0, 2.0), 0.5), 5.0)?;
    /// assert_eq!(path.start(), &start);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn start(&self) -> &Pose2<T> {
        &self.start
    }

    /// The goal pose.
    ///
    /// # Returns
    ///
    /// The goal pose, with course wrapped into $(-\pi, \pi]$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let goal = Pose2::new(Vector2::new(20.0, 2.0), 0.5);
    /// let path = DubinsPath::shortest(Pose2::new(Vector2::new(1.0, 2.0), 0.5), goal, 5.0)?;
    /// assert_eq!(path.goal(), &goal);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn goal(&self) -> &Pose2<T> {
        &self.goal
    }

    /// The minimum turn radius.
    ///
    /// # Returns
    ///
    /// The radius $\rho > 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let pose = Pose2::new(Vector2::zeros(), 0.0);
    /// assert_eq!(DubinsPath::shortest(pose, pose, 12.0)?.min_turn_radius(), 12.0);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn min_turn_radius(&self) -> T {
        self.min_turn_radius
    }

    /// The selected maneuver word.
    ///
    /// # Returns
    ///
    /// The [`DubinsWord`].
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, DubinsWord, Pose2};
    ///
    /// let path = DubinsPath::shortest(
    ///     Pose2::new(Vector2::zeros(), 0.0),
    ///     Pose2::new(Vector2::new(0.0, 40.0), PI),
    ///     20.0,
    /// )?;
    /// assert_eq!(path.word(), DubinsWord::PositiveStraightPositive);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn word(&self) -> DubinsWord {
        self.word
    }

    /// The three segments making up the path.
    ///
    /// # Returns
    ///
    /// A slice of the three [`DubinsSegment`] values in traversal order.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let pose = Pose2::new(Vector2::zeros(), 0.0);
    /// assert_eq!(DubinsPath::shortest(pose, pose, 5.0)?.segments().len(), 3);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn segments(&self) -> &[DubinsSegment<T>; 3] {
        &self.segments
    }

    /// The arc lengths of the three segments.
    ///
    /// # Returns
    ///
    /// `[l_1, l_2, l_3]`, each $\ge 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let path = DubinsPath::<f64>::shortest(
    ///     Pose2::new(Vector2::zeros(), 0.0),
    ///     Pose2::new(Vector2::new(30.0, 0.0), 0.0),
    ///     5.0,
    /// )?;
    /// let lengths = path.segment_lengths();
    /// assert!((lengths[1] - 30.0).abs() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn segment_lengths(&self) -> [T; 3] {
        [
            self.segments[0].length(),
            self.segments[1].length(),
            self.segments[2].length(),
        ]
    }

    /// The total arc length of the path.
    ///
    /// # Returns
    ///
    /// The length $L \ge 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let path = DubinsPath::<f64>::shortest(
    ///     Pose2::new(Vector2::zeros(), 0.0),
    ///     Pose2::new(Vector2::new(25.0, 0.0), 0.0),
    ///     5.0,
    /// )?;
    /// assert!((path.length() - 25.0).abs() < 1e-12);
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub const fn length(&self) -> T {
        self.length
    }

    /// Samples the pose and signed curvature at arc length `arc_length` (clamped to `[0, L]`).
    ///
    /// # Arguments
    ///
    /// * `arc_length` - Distance along the path from `start`.
    ///
    /// # Returns
    ///
    /// The pair `(pose, curvature)` with curvature $\kappa \in \lbrace -1/\rho, 0, +1/\rho \rbrace$.
    ///
    /// # Errors
    ///
    /// [`GuidanceError::NonFinite`] if `arc_length` is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector2;
    /// use orientate::GuidanceError;
    /// use orientate::vehicle::dubins::{DubinsPath, Pose2};
    ///
    /// let start = Pose2::new(Vector2::zeros(), 0.0);
    /// let goal = Pose2::new(Vector2::new(30.0, 20.0), 0.5);
    /// let path = DubinsPath::shortest(start, goal, 10.0)?;
    /// let (end, _) = path.sample(path.length())?;
    /// assert!((end.position - goal.position).norm() < 1e-9);
    /// assert_eq!(path.sample(f64::NAN), Err(GuidanceError::NonFinite));
    /// # Ok::<(), GuidanceError>(())
    /// ```
    pub fn sample(&self, arc_length: T) -> Result<(Pose2<T>, T), GuidanceError> {
        let clamped = finite(arc_length)?.clamp(T::zero(), self.length);
        if clamped == T::zero() {
            let curvature = if self.length == T::zero() {
                T::zero()
            } else {
                self.segments
                    .iter()
                    .find(|segment| segment.length() > T::zero())
                    .map_or_else(T::zero, |segment| segment.sample_at(T::zero()).1)
            };
            return Ok((self.start, curvature));
        }
        if clamped >= self.length {
            let curvature = self
                .segments
                .iter()
                .rfind(|segment| segment.length() > T::zero())
                .map_or_else(T::zero, |segment| segment.sample_at(segment.length()).1);
            return Ok((self.goal, curvature));
        }
        let mut remaining = clamped;
        let mut last_active: Option<&DubinsSegment<T>> = None;
        for segment in &self.segments {
            let segment_length = segment.length();
            if segment_length == T::zero() {
                continue;
            }
            last_active = Some(segment);
            if remaining < segment_length {
                return Ok(segment.sample_at(remaining));
            }
            remaining -= segment_length;
        }
        if let Some(segment) = last_active {
            return Ok(segment.sample_at(segment.length()));
        }
        Ok((self.goal, T::zero()))
    }
}

impl<T: RealField + Copy> Path for DubinsPath<T> {
    type Scalar = T;

    /// Projects `position` onto the closest of the three bounded segments.
    ///
    /// Ties break toward the later segment so traversal proceeds cleanly across junctions.
    fn project(&self, position: &Vector2<T>) -> Result<PathPoint<T>, GuidanceError> {
        finite_vector(position)?;
        let mut best: Option<(PathPoint<T>, T)> = None;
        if self.length > T::zero() {
            for segment in &self.segments {
                if segment.length() == T::zero() {
                    continue;
                }
                let (point, distance) = segment.project_point(position)?;
                if best.is_none_or(|(_, best_distance)| distance <= best_distance) {
                    best = Some((point, distance));
                }
            }
        }
        if let Some((point, _)) = best {
            Ok(point)
        } else {
            PathPoint::new(
                self.start.position,
                Vector2::new(self.start.course.cos(), self.start.course.sin()),
                T::zero(),
            )
        }
    }
}

/// Normalized unit-radius Dubins problem in canonical coordinates.
struct CanonicalProblem<T: RealField + Copy> {
    radius: T,
    distance: T,
    alpha: T,
    beta: T,
    sin_alpha: T,
    cos_alpha: T,
    sin_beta: T,
    cos_beta: T,
}

impl<T: RealField + Copy> CanonicalProblem<T> {
    fn new(start: Pose2<T>, goal: Pose2<T>, min_turn_radius: T) -> Result<Self, GuidanceError> {
        if !start.is_finite() || !goal.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let radius = positive(min_turn_radius)?;
        if !radius.recip().is_finite() {
            return Err(GuidanceError::InvalidParameter);
        }
        let delta = goal.position - start.position;
        finite_vector(&delta)?;
        // hypot neither overflows nor underflows in squaring the components.
        let raw_distance = delta.x.hypot(delta.y);
        if !raw_distance.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let distance = raw_distance / radius;
        if !distance.is_finite() {
            return Err(GuidanceError::NonFinite);
        }
        let chord_angle = if raw_distance > T::zero() {
            delta.y.atan2(delta.x)
        } else {
            T::zero()
        };
        let alpha = wrap_angle(start.course - chord_angle);
        let beta = wrap_angle(goal.course - chord_angle);
        Ok(Self {
            radius,
            distance,
            alpha,
            beta,
            sin_alpha: alpha.sin(),
            cos_alpha: alpha.cos(),
            sin_beta: beta.sin(),
            cos_beta: beta.cos(),
        })
    }

    /// $\operatorname{atan2}(y, x)$, or $\alpha$ when both vanish to rounding.
    ///
    /// Both vanish when the two turn circles coincide, which leaves the angle free. Choosing
    /// $\alpha$ gives a zero first turn, so identical poses get a zero-length path.
    fn heading_angle(&self, y: T, x: T) -> T {
        let tolerance = rounding_tolerance::<T>();
        if y.abs() <= tolerance && x.abs() <= tolerance {
            self.alpha
        } else {
            y.atan2(x)
        }
    }

    /// Computes `(straight, tangent_angle)` for a cross-tangent (`PSN` or `NSP`) path.
    ///
    /// `signed_sum_sin` is $+\sin\alpha + \sin\beta$ for `PSN` and $-(\sin\alpha + \sin\beta)$
    /// for `NSP`; `target_offset` is $-2$ for `PSN` and $+2$ for `NSP`.
    fn cross_tangent(&self, center_dx: T, center_dy: T, signed_sum_sin: T, target_offset: T) -> Option<(T, T)> {
        let two = T::one() + T::one();
        let distance = self.distance;
        if distance <= T::one() {
            let half_diff_sin = ((self.alpha - self.beta) / two).sin();
            let straight = if half_diff_sin == T::zero() && signed_sum_sin == T::zero() {
                distance
            } else {
                let chord_term = distance * (distance + two * signed_sum_sin);
                let heading_term = two * half_diff_sin;
                let straight_squared = chord_term - heading_term * heading_term;
                if straight_squared < T::zero() {
                    return None;
                }
                straight_squared.sqrt()
            };
            let cross = center_dy * straight - target_offset * center_dx;
            let dot = center_dx * straight + target_offset * center_dy;
            return Some((straight, cross.atan2(dot)));
        }
        let center_distance = center_dx.hypot(center_dy);
        if center_distance < two {
            return None;
        }
        let straight_squared = (center_distance - two) * (center_distance + two);
        let straight = if straight_squared.is_finite() {
            straight_squared.sqrt()
        } else {
            center_distance
        };
        let angle = center_dy.atan2(center_dx) - target_offset.atan2(straight);
        Some((straight, angle))
    }

    fn solve(&self, word: DubinsWord) -> Option<[T; 3]> {
        let two = T::one() + T::one();
        let four = two + two;
        let distance = self.distance;
        let (sin_alpha, cos_alpha, sin_beta, cos_beta) = (self.sin_alpha, self.cos_alpha, self.sin_beta, self.cos_beta);
        match word {
            DubinsWord::PositiveStraightPositive => {
                let center_dx = distance + (sin_alpha - sin_beta);
                let center_dy = cos_beta - cos_alpha;
                let straight = center_dx.hypot(center_dy);
                let angle = self.heading_angle(center_dy, center_dx);
                let first_turn = turn_angle(-self.alpha + angle);
                let second_turn = turn_angle(self.beta - angle);
                Some([first_turn, straight, second_turn])
            }
            DubinsWord::NegativeStraightNegative => {
                let center_dx = distance + (sin_beta - sin_alpha);
                let center_dy = cos_alpha - cos_beta;
                let straight = center_dx.hypot(center_dy);
                let angle = self.heading_angle(center_dy, center_dx);
                let first_turn = turn_angle(self.alpha - angle);
                let second_turn = turn_angle(-self.beta + angle);
                Some([first_turn, straight, second_turn])
            }
            DubinsWord::PositiveStraightNegative => {
                let signed_sum_sin = sin_alpha + sin_beta;
                let center_dx = distance + signed_sum_sin;
                let center_dy = -cos_alpha - cos_beta;
                let (straight, angle) = self.cross_tangent(center_dx, center_dy, signed_sum_sin, -two)?;
                let first_turn = turn_angle(-self.alpha + angle);
                let second_turn = turn_angle(-self.beta + angle);
                Some([first_turn, straight, second_turn])
            }
            DubinsWord::NegativeStraightPositive => {
                let signed_sum_sin = -(sin_alpha + sin_beta);
                let center_dx = distance + signed_sum_sin;
                let center_dy = cos_alpha + cos_beta;
                let (straight, angle) = self.cross_tangent(center_dx, center_dy, signed_sum_sin, two)?;
                let first_turn = turn_angle(self.alpha - angle);
                let second_turn = turn_angle(self.beta - angle);
                Some([first_turn, straight, second_turn])
            }
            DubinsWord::NegativePositiveNegative => {
                let center_dx = distance + (sin_beta - sin_alpha);
                let center_dy = cos_alpha - cos_beta;
                let center_distance = center_dx.hypot(center_dy);
                if center_distance > four {
                    return None;
                }
                if center_distance == T::zero() {
                    return Some([T::zero(), T::zero(), turn_angle(self.alpha - self.beta)]);
                }
                let middle_arc = T::two_pi() - two * (center_distance / four).asin();
                let angle = self.heading_angle(center_dy, center_dx);
                let first_turn = turn_angle(self.alpha - angle + middle_arc / two);
                let second_turn = turn_angle(self.alpha - self.beta - first_turn + middle_arc);
                Some([first_turn, middle_arc, second_turn])
            }
            DubinsWord::PositiveNegativePositive => {
                let center_dx = distance + (sin_alpha - sin_beta);
                let center_dy = cos_beta - cos_alpha;
                let center_distance = center_dx.hypot(center_dy);
                if center_distance > four {
                    return None;
                }
                if center_distance == T::zero() {
                    return Some([T::zero(), T::zero(), turn_angle(self.beta - self.alpha)]);
                }
                let middle_arc = T::two_pi() - two * (center_distance / four).asin();
                let angle = self.heading_angle(center_dy, center_dx);
                let first_turn = turn_angle(-self.alpha + angle + middle_arc / two);
                let second_turn = turn_angle(self.beta - self.alpha - first_turn + middle_arc);
                Some([first_turn, middle_arc, second_turn])
            }
        }
    }
}

/// Reduces `angle` into $[0, 2\pi)$.
fn mod_two_pi<T: RealField + Copy>(angle: T) -> T {
    let full = T::two_pi();
    let reduced = angle - full * (angle / full).floor();
    let reduced = if reduced >= full || reduced < T::zero() {
        let wrapped = angle % full;
        if wrapped < T::zero() { wrapped + full } else { wrapped }
    } else {
        reduced
    };
    // A tiny negative `angle` rounds `wrapped + full` up to `full` itself.
    if reduced >= full { T::zero() } else { reduced }
}

/// The rounding error tolerated in a canonical Dubins quantity, $4\epsilon$.
///
/// It is this tight because a straight leg amplifies an angular error: dropping a first turn of
/// $\delta$ moves the far end of a leg of length $L$ by $\delta L$.
fn rounding_tolerance<T: RealField + Copy>() -> T {
    T::default_epsilon() * constant::<T>(4.0)
}

/// Reduces a turn's `angle` into $[0, 2\pi)$, treating a full turn short only by rounding error as
/// no turn.
fn turn_angle<T: RealField + Copy>(angle: T) -> T {
    let reduced = mod_two_pi(angle);
    if T::two_pi() - reduced <= rounding_tolerance::<T>() {
        T::zero()
    } else {
        reduced
    }
}

/// Computes the forward angular offset in $[0, 2\pi)$ along `turn`'s direction.
fn positive_sweep_offset<T: RealField + Copy>(angle_delta: T, turn: Turn) -> T {
    match turn {
        Turn::Positive => mod_two_pi(angle_delta),
        Turn::Negative => mod_two_pi(-angle_delta),
    }
}

#[cfg(test)]
mod tests {
    use super::{DubinsPath, DubinsWord, Pose2};
    use crate::GuidanceError;
    use crate::vehicle::path::Path;
    use crate::vehicle::wrap_angle;
    use core::f64::consts::{FRAC_PI_2, PI};
    use nalgebra::Vector2;

    fn assert_path_reaches_goal(path: &DubinsPath<f64>, start: Pose2<f64>, goal: Pose2<f64>, tolerance: f64) {
        let (sampled_start, _) = path.sample(0.0).unwrap();
        let (sampled_end, _) = path.sample(path.length()).unwrap();
        assert!((sampled_start.position - start.position).norm() < tolerance);
        assert!(wrap_angle(sampled_start.course - start.course).abs() < tolerance);
        assert!((sampled_end.position - goal.position).norm() < tolerance);
        assert!(wrap_angle(sampled_end.course - goal.course).abs() < tolerance);

        // Verify the final segment endpoint itself matches the goal, independent of `sample`
        // snapping to `self.goal`.
        let last = path.segments()[2];
        let (segment_end, _) = last.sample_at(last.length());
        assert!(
            (segment_end.position - goal.position).norm() < tolerance,
            "{:?}: {:?} vs {:?}",
            path.word(),
            segment_end.position,
            goal.position
        );
        assert!(
            wrap_angle(segment_end.course - goal.course).abs() < tolerance,
            "{:?}: {} vs {}",
            path.word(),
            segment_end.course,
            goal.course
        );
    }

    #[test]
    fn every_feasible_word_connects_start_to_goal() {
        let cases = [
            (
                Pose2::new(Vector2::zeros(), 0.0),
                Pose2::new(Vector2::new(40.0, 20.0), FRAC_PI_2),
                12.0,
            ),
            (
                Pose2::new(Vector2::new(-10.0, 5.0), 0.7),
                Pose2::new(Vector2::new(15.0, -8.0), -2.1),
                10.0,
            ),
            (
                Pose2::new(Vector2::zeros(), 0.0),
                Pose2::new(Vector2::new(5.0, 0.0), PI),
                10.0,
            ),
            (
                Pose2::new(Vector2::zeros(), 0.3),
                Pose2::new(Vector2::zeros(), 0.3 + PI),
                8.0,
            ),
            (
                Pose2::new(Vector2::zeros(), 0.0),
                Pose2::new(Vector2::new(0.0, 40.0), PI),
                20.0,
            ),
        ];
        for (start, goal, radius) in cases {
            let shortest = DubinsPath::shortest(start, goal, radius).unwrap();
            assert_path_reaches_goal(&shortest, start, goal, 1e-9);
            assert!(shortest.length() + 1e-9 >= (goal.position - start.position).norm());
            for word in DubinsWord::ALL {
                if let Some(candidate) = DubinsPath::with_word(start, goal, radius, word).unwrap() {
                    assert_path_reaches_goal(&candidate, start, goal, 1e-9);
                    assert!(shortest.length() <= candidate.length() + 1e-9);
                }
            }
            // Reversing both poses with flipped courses preserves shortest length.
            let rev_start = Pose2::new(goal.position, wrap_angle(goal.course + PI));
            let rev_goal = Pose2::new(start.position, wrap_angle(start.course + PI));
            let reversed = DubinsPath::shortest(rev_start, rev_goal, radius).unwrap();
            assert!((shortest.length() - reversed.length()).abs() < 1e-9);
        }
    }

    #[test]
    fn identical_and_opposite_coincident_poses_work() {
        let pose = Pose2::new(Vector2::new(3.0, -4.0), 0.25);
        let zero = DubinsPath::shortest(pose, pose, 10.0).unwrap();
        assert!(zero.length() < 1e-12);
        let opposite = Pose2::new(pose.position, pose.course + PI);
        let uturn = DubinsPath::shortest(pose, opposite, 10.0).unwrap();
        assert_path_reaches_goal(&uturn, pose, opposite, 1e-9);
        // Known shortest turn-in-place for d = 0, delta = pi is <= 7 pi / 3 * r.
        assert!(uturn.length() <= (7.0 * PI / 3.0) * 10.0 + 1e-9);
    }

    #[test]
    fn projection_and_validation_work_in_f32_and_f64() {
        let start = Pose2::new(Vector2::zeros(), 0.0);
        let goal = Pose2::new(Vector2::new(0.0, 40.0), PI);
        let path = DubinsPath::shortest(start, goal, 20.0).unwrap();
        let projected = path.project(&Vector2::new(30.0, 20.0)).unwrap();
        assert!((projected.point() - Vector2::new(20.0, 20.0)).norm() < 1e-12);
        assert!((projected.curvature() - 0.05).abs() < 1e-12);

        let path_f32 = DubinsPath::shortest(
            Pose2::new(Vector2::zeros(), 0.0_f32),
            Pose2::new(Vector2::new(30.0, 10.0), 0.5),
            8.0,
        )
        .unwrap();
        assert!(path_f32.length().is_finite());

        assert_eq!(
            DubinsPath::shortest(Pose2::new(Vector2::new(f64::NAN, 0.0), 0.0), goal, 10.0),
            Err(GuidanceError::NonFinite)
        );
        assert_eq!(
            DubinsPath::shortest(start, goal, -5.0),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            DubinsPath::shortest(start, goal, 1e-320),
            Err(GuidanceError::InvalidParameter)
        );
        assert_eq!(
            path.project(&Vector2::new(f64::INFINITY, 0.0)),
            Err(GuidanceError::NonFinite)
        );
    }
}
