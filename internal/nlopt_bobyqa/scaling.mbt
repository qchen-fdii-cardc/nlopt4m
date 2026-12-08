// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c and src/util/rescale.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct ScaledProblem {
  scales : Array[Double]
  point : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  initial_radius : Double
  final_radius : Double
}

///|
/// Scale free coordinates and tolerances as in NLopt's BOBYQA wrapper.
pub fn scale_problem(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  steps : ArrayView[Double],
  relative_tolerance : Double,
  absolute_tolerances : ArrayView[Double],
) -> ScaledProblem raise @common.OptimizeError {
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    steps.length() != n ||
    absolute_tolerances.length() != n ||
    !relative_tolerance.is_finite() ||
    relative_tolerance < 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA scaling dimensions or tolerance",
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
        "invalid BOBYQA bounds or initial step",
      )
    }
  }
  let scales = Array::make(n, 1.0)
  let point = Array::make(n, 0.0)
  let scaled_lower = Array::make(n, 0.0)
  let scaled_upper = Array::make(n, 0.0)
  let radius = steps[0].abs()
  let mut final_radius = relative_tolerance * radius
  for i in 0..<n {
    if i > 0 {
      scales[i] = steps[i] / steps[0]
      if scales[i] == 0.0 || !scales[i].is_finite() {
        raise @common.OptimizeError::InvalidInput(
          "invalid BOBYQA step rescaling",
        )
      }
    }
    point[i] = initial[i] / scales[i]
    let a = lower[i] / scales[i]
    let b = upper[i] / scales[i]
    if !point[i].is_finite() ||
      (lower[i].is_finite() && !a.is_finite()) ||
      (upper[i].is_finite() && !b.is_finite()) {
      raise @common.OptimizeError::NumericalFailure("BOBYQA rescaling overflow")
    }
    scaled_lower[i] = a.min(b)
    scaled_upper[i] = a.max(b)
    final_radius = final_radius.max(absolute_tolerances[i] / scales[i].abs())
  }
  if !final_radius.is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA final radius overflow",
    )
  }
  {
    scales,
    point,
    lower: scaled_lower,
    upper: scaled_upper,
    initial_radius: radius,
    final_radius,
  }
}
