// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
/// Apply SLSQP's Powell-damped BFGS update to packed LDL' factors.
pub fn update_bfgs(
  factors : ArrayView[Double],
  step : ArrayView[Double],
  gradient : ArrayView[Double],
  constraint_columns : ArrayView[Array[Double]],
  multipliers : ArrayView[Double],
  previous_lagrangian_gradient : ArrayView[Double],
) -> Array[Double] raise @common.OptimizeError {
  let n = step.length()
  let m = multipliers.length()
  if n <= 0 ||
    factors.length().to_int64() != n.to_int64() * (n.to_int64() + 1L) / 2L ||
    gradient.length() != n ||
    previous_lagrangian_gradient.length() != n ||
    constraint_columns.length() != n ||
    factors.any(x => !x.is_finite()) ||
    step.any(x => !x.is_finite()) ||
    gradient.any(x => !x.is_finite()) ||
    multipliers.any(x => !x.is_finite()) ||
    previous_lagrangian_gradient.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid SLSQP BFGS update")
  }
  for column in constraint_columns {
    if column.length() != m || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP BFGS Jacobian")
    }
  }
  let u = [
    for i in 0..<n => {
      let mut dot = 0.0
      for j in 0..<m {
        dot += constraint_columns[i][j] * multipliers[j]
      }
      gradient[i] - dot - previous_lagrangian_gradient[i]
    }
  ]
  let v = Array::make(n, 0.0)
  let mut index = 0
  for i in 0..<n {
    let mut dot = 0.0
    for j in (i + 1)..<n {
      dot += factors[index + j - i] * step[j]
    }
    v[i] = (step[i] + dot) * factors[index]
    index += n - i
  }
  for offset in 0..<n {
    let i = n - 1 - offset
    let mut dot = 0.0
    let mut index = i
    for j in 0..<i {
      dot += factors[index] * v[j]
      index += n - j - 1
    }
    v[i] += dot
  }
  let mut curvature = 0.0
  let mut quadratic = 0.0
  for i in 0..<n {
    curvature += step[i] * u[i]
    quadratic += step[i] * v[i]
  }
  let threshold = 0.2 * quadratic
  if curvature < threshold {
    let weight = (quadratic - threshold) / (quadratic - curvature)
    curvature = threshold
    for i in 0..<n {
      u[i] = weight * u[i] + (1.0 - weight) * v[i]
    }
  }
  if !curvature.is_finite() ||
    !quadratic.is_finite() ||
    curvature <= 0.0 ||
    quadratic <= 0.0 ||
    u.any(x => !x.is_finite()) ||
    v.any(x => !x.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "invalid SLSQP BFGS curvature",
    )
  }
  let updated = update_ldl(factors, u, 1.0 / curvature)
  update_ldl(updated, v, -1.0 / quadratic)
}
