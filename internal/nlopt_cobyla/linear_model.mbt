// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct LinearModel {
  gradients : Array[Array[Double]]
  rhs : Array[Double]
  objective_direction : Array[Double]
}

///|
/// Build COBYLA's constraint and negative objective gradients from simplex
/// samples. The last sample is the pole; other samples correspond to rows of
/// the inverse displacement matrix. Each sample stores the nonnegative-form
/// constraint values followed by the objective value.
pub fn linear_model(
  inverse : ArrayView[Array[Double]],
  samples : ArrayView[Array[Double]],
) -> LinearModel raise @common.OptimizeError {
  let n = inverse.length()
  if n == 0 ||
    samples.length() != n + 1 ||
    inverse.any(row => row.length() != n || row.any(value => !value.is_finite())) ||
    samples[n].is_empty() {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA simplex model")
  }
  let columns = samples[n].length()
  if samples.any(row => {
      row.length() != columns || row.any(value => !value.is_finite())
    }) {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA simplex samples")
  }
  let gradients = [ for _ in 0..<(columns - 1) => Array::make(n, 0.0) ]
  let rhs = Array::make(columns - 1, 0.0)
  let objective_direction = Array::make(n, 0.0)
  let differences = Array::make(n, 0.0)
  for k in 0..<columns {
    let offset = -samples[n][k]
    for j in 0..<n {
      differences[j] = samples[j][k] + offset
    }
    if k < columns - 1 {
      rhs[k] = offset
    }
    for i in 0..<n {
      let mut value = 0.0
      for j in 0..<n {
        value += differences[j] * inverse[j][i]
      }
      if !value.is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "COBYLA linear model overflow",
        )
      }
      if k == columns - 1 {
        objective_direction[i] = -value
      } else {
        gradients[k][i] = value
      }
    }
  }
  { gradients, rhs, objective_direction, }
}
