// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) enum LsqResult {
  Solution(Array[Double], Array[Double])
  Incompatible
  RankDeficientEquality
  RankDeficientInequalityObjective
  RankDeficientUnconstrainedObjective
  IterationLimit
}

///|
/// SLSQP's quadratic subproblem with packed LDL factors and bounds.
/// A restoration diagonal adds the final artificial coordinate.
pub fn quadratic_subproblem(
  factors : ArrayView[Double],
  gradient : ArrayView[Double],
  constraint_columns : ArrayView[Array[Double]],
  constraint_values : ArrayView[Double],
  equalities : Int32,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  restoration_diagonal : Double?,
) -> LsqResult raise @common.OptimizeError {
  let n = gradient.length()
  let m = constraint_values.length()
  let original_n = if restoration_diagonal is Some(_) { n - 1 } else { n }
  if n <= 0 ||
    original_n < 0 ||
    equalities < 0 ||
    equalities > m ||
    equalities > n ||
    lower.length() != n ||
    upper.length() != n ||
    constraint_columns.length() != n ||
    (m - equalities).to_int64() + 2L * n.to_int64() > 2147483647L ||
    factors.length().to_int64() !=
    original_n.to_int64() * (original_n.to_int64() + 1L) / 2L ||
    gradient.any(x => !x.is_finite()) ||
    factors.any(x => !x.is_finite()) ||
    constraint_values.any(x => !x.is_finite()) ||
    lower.any(x => x.is_nan()) ||
    upper.any(x => x.is_nan()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP quadratic subproblem",
    )
  }
  if restoration_diagonal is Some(value) && !value.is_finite() {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP restoration diagonal",
    )
  }
  for column in constraint_columns {
    if column.length() != m || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput(
        "invalid SLSQP quadratic constraints",
      )
    }
  }
  let e = [ for _ in 0..<n => Array::make(n, 0.0) ]
  let f = Array::make(n, 0.0)
  let mut offset = 0
  for i in 0..<original_n {
    let diagonal = factors[offset].sqrt()
    if !diagonal.is_finite() || diagonal == 0.0 {
      raise @common.OptimizeError::NumericalFailure(
        "invalid SLSQP LDL diagonal",
      )
    }
    e[i][i] = diagonal
    for j in (i + 1)..<original_n {
      e[j][i] = diagonal * factors[offset + j - i]
      if !e[j][i].is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "SLSQP LDL factor overflow",
        )
      }
    }
    let mut dot = 0.0
    for j in 0..<i {
      dot += e[i][j] * f[j]
    }
    f[i] = (gradient[i] - dot) / diagonal
    if !f[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "SLSQP quadratic gradient overflow",
      )
    }
    offset += original_n - i
  }
  if restoration_diagonal is Some(value) {
    e[n - 1][n - 1] = value
  }
  for i in 0..<n {
    f[i] = -f[i]
  }
  let c = [ for column in constraint_columns => column[:equalities].to_owned() ]
  let d = [ for i in 0..<equalities => -constraint_values[i] ]
  let inequalities = m - equalities
  let g = [
    for j in 0..<n => {
      let column = Array::make(inequalities + 2 * n, 0.0)
      for i in 0..<inequalities {
        column[i] = constraint_columns[j][equalities + i]
      }
      if lower[j].is_finite() {
        column[inequalities + j] = 1.0
      }
      if upper[j].is_finite() {
        column[inequalities + n + j] = -1.0
      }
      column
    }
  ]
  let h = [ for i in 0..<inequalities => -constraint_values[equalities + i] ]
  for i in 0..<n {
    h.push(if lower[i].is_finite() { lower[i] } else { 0.0 })
  }
  for i in 0..<n {
    h.push(if upper[i].is_finite() { -upper[i] } else { 0.0 })
  }
  match least_squares_equalities_inequalities(c, d, e, f, g, h) {
    Incompatible => Incompatible
    RankDeficientEquality => RankDeficientEquality
    RankDeficientInequalityObjective => RankDeficientInequalityObjective
    RankDeficientUnconstrainedObjective => RankDeficientUnconstrainedObjective
    IterationLimit => IterationLimit
    Solution(point, _, eq_multipliers, ineq_multipliers) => {
      let multipliers = eq_multipliers.copy()
      for i in 0..<inequalities {
        multipliers.push(ineq_multipliers[i])
      }
      for i in 0..<original_n {
        multipliers.push(ineq_multipliers[inequalities + i])
      }
      for i in 0..<original_n {
        multipliers.push(ineq_multipliers[inequalities + n + i])
      }
      for i in 0..<n {
        if point[i] < lower[i] {
          point[i] = lower[i]
        } else if point[i] > upper[i] {
          point[i] = upper[i]
        }
        if !point[i].is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "invalid SLSQP quadratic solution",
          )
        }
      }
      Solution(point, multipliers)
    }
  }
}
