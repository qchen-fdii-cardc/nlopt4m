// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct AdjustedInitial {
  point : Array[Double]
  lower_displacement : Array[Double]
  upper_displacement : Array[Double]
}

///|
/// Adjust an already rescaled initial point for the initial trust region.
pub fn adjust_initial(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  radius : Double,
) -> AdjustedInitial raise @common.OptimizeError {
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    !(2.0 * radius).is_finite() {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA initial point or radius",
    )
  }
  let point = initial.to_owned()
  let sl = Array::make(n, 0.0)
  let su = Array::make(n, 0.0)
  for j in 0..<n {
    if !point[j].is_finite() ||
      lower[j].is_nan() ||
      upper[j].is_nan() ||
      point[j] < lower[j] ||
      point[j] > upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA initial bounds")
    }
    let width = upper[j] - lower[j]
    sl[j] = lower[j] - point[j]
    su[j] = upper[j] - point[j]
    if (lower[j].is_finite() && !sl[j].is_finite()) ||
      (upper[j].is_finite() && !su[j].is_finite()) ||
      (lower[j].is_finite() && upper[j].is_finite() && !width.is_finite()) {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA bound displacement overflow",
      )
    }
    if width < radius + radius {
      raise @common.OptimizeError::InvalidInput(
        "BOBYQA bounds narrower than twice the initial radius",
      )
    }
    if sl[j] >= -radius {
      if sl[j] >= 0.0 {
        point[j] = lower[j]
        sl[j] = 0.0
        su[j] = width
      } else {
        point[j] = lower[j] + radius
        sl[j] = -radius
        su[j] = (upper[j] - point[j]).max(radius)
      }
    } else if su[j] <= radius {
      if su[j] <= 0.0 {
        point[j] = upper[j]
        sl[j] = -width
        su[j] = 0.0
      } else {
        point[j] = upper[j] - radius
        sl[j] = (lower[j] - point[j]).min(-radius)
        su[j] = radius
      }
    }
    if !point[j].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA initial point overflow",
      )
    }
  }
  { point, lower_displacement: sl, upper_displacement: su, }
}
