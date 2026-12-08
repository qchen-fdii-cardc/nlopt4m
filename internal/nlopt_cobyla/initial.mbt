// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c and src/util/rescale.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct InitialSimplex {
  scales : Array[Double]
  point : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  diagonal : Array[Double]
  inverse_diagonal : Array[Double]
  initial_radius : Double
  final_radius : Double
}

///|
/// Prepare the scaled initial simplex used by NLopt COBYLA. Fixed
/// coordinates must already have been eliminated by the caller. As in NLopt,
/// a fallback vertex can exceed the box; evaluation must clamp it.
pub fn initial_simplex(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  steps : ArrayView[Double],
  relative_tolerance : Double,
  absolute_tolerances : ArrayView[Double],
) -> InitialSimplex raise @common.OptimizeError {
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    steps.length() != n ||
    absolute_tolerances.length() != n ||
    !relative_tolerance.is_finite() ||
    relative_tolerance < 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid COBYLA dimensions or tolerance",
    )
  }
  for i in 0..<n {
    if !initial[i].is_finite() ||
      lower[i].is_nan() ||
      upper[i].is_nan() ||
      lower[i] >= upper[i] ||
      initial[i] < lower[i] ||
      initial[i] > upper[i] ||
      !steps[i].is_finite() ||
      steps[i] == 0.0 ||
      !absolute_tolerances[i].is_finite() ||
      absolute_tolerances[i] < 0.0 {
      raise @common.OptimizeError::InvalidInput(
        "invalid COBYLA bounds or initial step",
      )
    }
  }
  let scales = Array::make(n, 1.0)
  if n > 1 {
    for i in 1..<n {
      scales[i] = steps[i] / steps[0]
      if scales[i] == 0.0 || !scales[i].is_finite() {
        raise @common.OptimizeError::InvalidInput(
          "invalid COBYLA step rescaling",
        )
      }
    }
  }
  let radius = steps[0].abs()
  let mut final_radius = relative_tolerance * radius
  let point = Array::make(n, 0.0)
  let scaled_lower = Array::make(n, 0.0)
  let scaled_upper = Array::make(n, 0.0)
  let diagonal = Array::make(n, 0.0)
  let inverse_diagonal = Array::make(n, 0.0)
  for i in 0..<n {
    point[i] = initial[i] / scales[i]
    let a = lower[i] / scales[i]
    let b = upper[i] / scales[i]
    scaled_lower[i] = a.min(b)
    scaled_upper[i] = a.max(b)
    if !point[i].is_finite() ||
      (lower[i].is_finite() && !a.is_finite()) ||
      (upper[i].is_finite() && !b.is_finite()) {
      raise @common.OptimizeError::NumericalFailure("COBYLA rescaling overflow")
    }
    final_radius = final_radius.max(absolute_tolerances[i] / scales[i].abs())
    let mut displacement = radius
    if point[i] + radius > scaled_upper[i] {
      if point[i] - radius >= scaled_lower[i] {
        displacement = -radius
      } else if scaled_upper[i] - point[i] > point[i] - scaled_lower[i] {
        displacement = 0.5 * (scaled_upper[i] - point[i])
      } else {
        displacement = 0.5 * (point[i] - scaled_lower[i])
      }
    }
    diagonal[i] = displacement
    inverse_diagonal[i] = 1.0 / displacement
    if displacement == 0.0 || !inverse_diagonal[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "COBYLA initial simplex is singular",
      )
    }
  }
  if !final_radius.is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "COBYLA final radius overflow",
    )
  }
  {
    scales,
    point,
    lower: scaled_lower,
    upper: scaled_upper,
    diagonal,
    inverse_diagonal,
    initial_radius: radius,
    final_radius,
  }
}

///|
/// Advance NLopt COBYLA's deterministic simplex-repair generator.
pub fn simplex_random(
  seed : Ref[UInt32],
  lower : Double,
  upper : Double,
) -> Double {
  seed.val = seed.val * 1103515245U + 12345U
  lower + seed.val.to_double() * (upper - lower) / 4294967295.0
}
