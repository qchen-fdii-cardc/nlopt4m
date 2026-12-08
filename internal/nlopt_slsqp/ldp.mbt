// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) enum LdpResult {
  Solution(Array[Double], Double, Array[Double])
  Incompatible
  IterationLimit
}

///|
/// Minimize the Euclidean norm subject to G*x >= h, with column-major G.
pub fn least_distance(
  columns : ArrayView[Array[Double]],
  rhs : ArrayView[Double],
) -> LdpResult raise @common.OptimizeError {
  let n = columns.length()
  let m = rhs.length()
  if n <= 0 || n == 2147483647 || rhs.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP LDP dimensions or rhs",
    )
  }
  for column in columns {
    if column.length() != m || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP LDP matrix")
    }
  }
  if m == 0 {
    return Solution(Array::make(n, 0.0), 0.0, [])
  }
  let dual_columns = [
    for constraint in 0..<m => {
      [
        for coordinate in 0..<(n + 1) => {
          if coordinate == n {
            rhs[constraint]
          } else {
            columns[coordinate][constraint]
          }
        }
      ]
    }
  ]
  let target = Array::make(n + 1, 0.0)
  target[n] = 1.0
  let dual = nonnegative_least_squares(dual_columns, target)
  if dual.stop is IterationLimit {
    return IterationLimit
  }
  if dual.residual_norm <= 0.0 {
    return Incompatible
  }
  let mut dot = 0.0
  for i in 0..<m {
    dot += rhs[i] * dual.solution[i]
  }
  let denominator = 1.0 - dot
  if !denominator.is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "SLSQP LDP denominator overflow",
    )
  }
  if 1.0 + denominator - 1.0 <= 0.0 {
    return Incompatible
  }
  let factor = 1.0 / denominator
  let solution : Array[Double] = []
  for column in columns {
    let mut sum = 0.0
    for i in 0..<m {
      sum += column[i] * dual.solution[i]
    }
    solution.push(factor * sum)
  }
  let multipliers = [ for value in dual.solution => value * factor ]
  if solution.any(x => !x.is_finite()) || multipliers.any(x => !x.is_finite()) {
    raise @common.OptimizeError::NumericalFailure("SLSQP LDP solution overflow")
  }
  Solution(solution, nnls_norm(solution[:]), multipliers)
}
