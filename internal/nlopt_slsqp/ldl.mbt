// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
/// Apply SLSQP's rank-one update to packed LDL' factors.
pub fn update_ldl(
  factors : ArrayView[Double],
  vector : ArrayView[Double],
  sigma : Double,
) -> Array[Double] raise @common.OptimizeError {
  let n = vector.length()
  if n <= 0 ||
    factors.length().to_int64() != n.to_int64() * (n.to_int64() + 1L) / 2L ||
    !sigma.is_finite() ||
    factors.any(x => !x.is_finite()) ||
    vector.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid SLSQP LDL update")
  }
  let a = factors.to_owned()
  let z = vector.to_owned()
  let w = Array::make(n, 0.0)
  let mut diagonal = 0
  for i in 0..<n {
    if a[diagonal] <= 0.0 {
      raise @common.OptimizeError::NumericalFailure(
        "nonpositive SLSQP LDL diagonal",
      )
    }
    diagonal += n - i
  }
  if sigma == 0.0 {
    return a
  }
  let mut index = 0
  let mut t = 1.0 / sigma
  if sigma < 0.0 {
    for i in 0..<n {
      w[i] = z[i]
    }
    for i in 0..<n {
      let v = w[i]
      t += v * v / a[index]
      for j in (i + 1)..<n {
        index += 1
        w[j] -= v * a[index]
      }
      index += 1
    }
    if t >= 0.0 {
      t = 2.22e-16 / sigma
    }
    for offset in 0..<n {
      let j = n - 1 - offset
      index -= offset + 1
      let u = w[j]
      w[j] = t
      t -= u * u / a[index]
    }
  }
  for i in 0..<n {
    let v = z[i]
    let delta = v / a[index]
    let tp = if sigma < 0.0 { w[i] } else { t + delta * v }
    let alpha = tp / t
    a[index] *= alpha
    if i < n - 1 {
      let beta = delta / tp
      if alpha > 4.0 {
        let gamma = t / tp
        for j in (i + 1)..<n {
          index += 1
          let u = a[index]
          a[index] = gamma * u + beta * z[j]
          z[j] -= v * u
        }
      } else {
        for j in (i + 1)..<n {
          index += 1
          z[j] -= v * a[index]
          a[index] += beta * z[j]
        }
      }
      index += 1
      t = tp
    }
  }
  if a.any(x => !x.is_finite()) {
    raise @common.OptimizeError::NumericalFailure("SLSQP LDL update overflow")
  }
  a
}
