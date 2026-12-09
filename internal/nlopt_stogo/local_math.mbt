// Adapted from NLopt 2.11.0 src/algs/stogo/linalg.cc and local.cc.
// Copyright (c) 1998 S. Zertchaninov and K. Madsen.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
fn dot(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let mut result = 0.0
  for i in 0..<a.length() {
    result += a[i] * b[i]
  }
  result
}

///|
fn norm(a : ArrayView[Double]) -> Double {
  dot(a, a).sqrt()
}

///|
fn matrix_vector(
  matrix : Array[Array[Double]],
  x : ArrayView[Double],
  scale : Double,
  transpose~ : Bool = false,
) -> Array[Double] {
  [
    for i in 0..<x.length() => {
      let mut sum = 0.0
      for j in 0..<x.length() {
        let value = if transpose { matrix[j][i] } else { matrix[i][j] }
        sum += value * x[j] * scale
      }
      sum
    }
  ]
}

///|
fn rank_update(
  matrix : Array[Array[Double]],
  alpha : Double,
  x : ArrayView[Double],
  y : ArrayView[Double],
) -> Unit {
  for i in 0..<x.length() {
    for j in 0..<x.length() {
      matrix[i][j] = alpha * x[i] * y[j] + matrix[i][j]
    }
  }
}

///|
fn dogleg(
  gradient : Array[Double],
  b : Array[Array[Double]],
  h : Array[Array[Double]],
  delta : Double,
) -> Array[Double] raise @common.OptimizeError {
  let steepest = gradient.map(x => -x)
  let mut nrm_sd = norm(steepest)
  let newton = matrix_vector(h, gradient, -1.0)
  let nrm_hn = norm(newton)
  if nrm_hn < delta {
    return newton
  }
  let bg = matrix_vector(b, gradient, 1.0)
  let curvature = dot(gradient, bg)
  if curvature == 0.0 {
    raise @common.OptimizeError::NumericalFailure("unstable StoGO dogleg")
  }
  let alpha = nrm_sd * nrm_sd / curvature
  for i in 0..<steepest.length() {
    steepest[i] *= alpha
  }
  nrm_sd = alpha.abs() * nrm_sd
  if nrm_sd >= delta {
    let gamma = delta / nrm_sd
    return steepest.map(x => gamma * x)
  }
  let d2 = delta * delta
  let s2 = nrm_sd * nrm_sd
  let snrm_hn = nrm_hn * nrm_hn
  let tmp = dot(newton, steepest)
  let den = tmp -
    s2 +
    ((tmp - d2) * (tmp - d2) + (snrm_hn - d2) * (d2 - s2)).sqrt()
  if den == 0.0 || !den.is_finite() {
    raise @common.OptimizeError::NumericalFailure("unstable StoGO dogleg")
  }
  let beta = (d2 - s2) / den
  [
    for i in 0..<gradient.length() => {
      (1.0 - beta) * steepest[i] + beta * newton[i]
    }
  ]
}
