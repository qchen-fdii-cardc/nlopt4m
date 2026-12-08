// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct LagrangeValues {
  w : Array[Double]
  vlag : Array[Double]
  beta : Double
}

///|
/// Compute the interpolation-update vector and denominator coefficient.
/// Geometry steps use the requested squared radius, even if a bounded
/// subproblem produces a shorter step.
pub fn lagrange_values(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  best : Int32,
  step : ArrayView[Double],
  squared_length? : Double,
) -> LagrangeValues raise @common.OptimizeError {
  let npt = validate_interpolation_geometry(points, center, bmat, zmat, idz)
  let n = center.length()
  if best < 0 ||
    best >= npt ||
    step.length() != n ||
    step.any(value => !value.is_finite()) ||
    (squared_length is Some(length) && (!length.is_finite() || length < 0.0)) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA Lagrange values")
  }
  let w = Array::make(npt, 0.0)
  let vlag = Array::make(npt + n, 0.0)
  for k in 0..<npt {
    let mut suma = 0.0
    let mut sumb = 0.0
    let mut sum = 0.0
    for j in 0..<n {
      suma += points[j][k] * step[j]
      sumb += points[j][k] * center[j]
      sum += bmat[j][k] * step[j]
    }
    w[k] = suma * (0.5 * suma + sumb)
    vlag[k] = sum
  }
  let mut beta = 0.0
  for k in 0..<zmat.length() {
    let mut sum = 0.0
    for i in 0..<npt {
      sum += zmat[k][i] * w[i]
    }
    if k + 1 < idz {
      beta += sum * sum
      sum = -sum
    } else {
      beta -= sum * sum
    }
    for i in 0..<npt {
      vlag[i] += sum * zmat[k][i]
    }
  }
  let mut bsum = 0.0
  let mut dx = 0.0
  let mut dsq = 0.0
  let mut xoptsq = 0.0
  for j in 0..<n {
    let mut sum = 0.0
    for i in 0..<npt {
      sum += w[i] * bmat[j][i]
    }
    bsum += sum * step[j]
    for k in 0..<n {
      sum += bmat[k][npt + j] * step[k]
    }
    vlag[npt + j] = sum
    bsum += sum * step[j]
    dx += step[j] * center[j]
    dsq += step[j] * step[j]
    xoptsq += center[j] * center[j]
  }
  if squared_length is Some(length) {
    dsq = length
  }
  beta = dx * dx + dsq * (xoptsq + dx + dx + 0.5 * dsq) + beta - bsum
  vlag[best] += 1.0
  check_finite(w)
  check_finite(vlag)
  check_finite([beta])
  { w, vlag, beta, }
}
