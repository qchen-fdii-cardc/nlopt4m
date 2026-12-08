// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) enum LsiResult {
  Solution(Array[Double], Double, Array[Double])
  Incompatible
  RankDeficient
  IterationLimit
}

///|
/// Minimize ||E*x-f|| subject to G*x >= h, with column-major matrices.
pub fn least_squares_inequalities(
  e_columns : ArrayView[Array[Double]],
  f : ArrayView[Double],
  g_columns : ArrayView[Array[Double]],
  h : ArrayView[Double],
) -> LsiResult raise @common.OptimizeError {
  let n = e_columns.length()
  let me = f.length()
  let mg = h.length()
  if n <= 0 ||
    me < n ||
    g_columns.length() != n ||
    f.any(x => !x.is_finite()) ||
    h.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP LSI dimensions or rhs",
    )
  }
  for column in e_columns {
    if column.length() != me || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP LSI matrix E")
    }
  }
  for column in g_columns {
    if column.length() != mg || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP LSI matrix G")
    }
  }
  let e = [ for column in e_columns => column.copy() ]
  let transformed_f = f.to_owned()
  let g = [ for column in g_columns => column.copy() ]
  let transformed_h = h.to_owned()
  for i in 0..<n {
    let up = householder(
      true,
      i,
      i + 1,
      me,
      e[i],
      0,
      1,
      0.0,
      transformed_f,
      0,
      1,
      1,
      0,
    )
    for j in (i + 1)..<n {
      ignore(householder(false, i, i + 1, me, e[i], 0, 1, up, e[j], 0, 1, 1, 1))
    }
    ignore(
      householder(
        false,
        i,
        i + 1,
        me,
        e[i],
        0,
        1,
        up,
        transformed_f,
        0,
        1,
        1,
        1,
      ),
    )
  }
  for i in 0..<mg {
    for j in 0..<n {
      if e[j][j].abs() < 2.22e-16 {
        return RankDeficient
      }
      let mut dot = 0.0
      for k in 0..<j {
        dot += g[k][i] * e[j][k]
      }
      g[j][i] = (g[j][i] - dot) / e[j][j]
      if !g[j][i].is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "SLSQP LSI constraint overflow",
        )
      }
    }
    let mut dot = 0.0
    for j in 0..<n {
      dot += g[j][i] * transformed_f[j]
    }
    transformed_h[i] -= dot
    if !transformed_h[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure("SLSQP LSI rhs overflow")
    }
  }
  match least_distance(g, transformed_h) {
    Incompatible => Incompatible
    IterationLimit => IterationLimit
    Solution(x, distance, multipliers) => {
      for i in 0..<n {
        x[i] += transformed_f[i]
      }
      for offset in 0..<n {
        let i = n - 1 - offset
        let mut dot = 0.0
        for j in (i + 1)..<n {
          dot += e[j][i] * x[j]
        }
        x[i] = (x[i] - dot) / e[i][i]
        if !x[i].is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "singular SLSQP LSI system",
          )
        }
      }
      let tail = nnls_norm(transformed_f[n:])
      let norm = (distance * distance + tail * tail).sqrt()
      if !norm.is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "SLSQP LSI residual overflow",
        )
      }
      Solution(x, norm, multipliers)
    }
  }
}
