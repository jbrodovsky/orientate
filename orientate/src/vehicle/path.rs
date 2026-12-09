//! Path following (v0.1, planned): LOS and ILOS, pure pursuit and vector field guidance.
//!
//! Lookahead-based line-of-sight guidance commands a course from the cross-track error $e$,
//! and integral LOS adds a term that cancels a steady current or wind:
//!
//! ```math
//! \chi_d = \chi_p - \arctan\!\left( \frac{e + \sigma e_{\text{int}}}{\Delta} \right),
//! \qquad \dot{e}_{\text{int}} = \frac{\Delta\, e}{(e + \sigma e_{\text{int}})^2 + \Delta^2}
//! ```
//!
//! Pure pursuit steers toward a point a fixed distance ahead on the path, and vector field
//! guidance follows a field of desired courses that converges onto straight lines and orbits.
//!
//! Nothing is implemented yet.
