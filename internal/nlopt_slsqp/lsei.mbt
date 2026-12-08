// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) enum LseiResult {
  Solution(Array[Double], Double?, Array[Double], Array[Double])
  Incompatible
  RankDeficientEquality
  RankDeficientInequalityObjective
  RankDeficientUnconstrainedObjective
  IterationLimit
}

///|
/// Minimize ||E*x-f|| subject to C*x=d and G*x>=h.
/// Matrices are column-major. The residual is absent when C fixes all
/// coordinates, where the pinned C routine leaves its output norm unchanged.
/// In that case the pinned routine also does not test the inequalities.
pub fn least_squares_equalities_inequalities(
  c_columns : ArrayView[Array[Double]],
  d : ArrayView[Double],
  e_columns : ArrayView[Array[Double]],
  f : ArrayView[Double],
  g_columns : ArrayView[Array[Double]],
  h : ArrayView[Double],
) -> LseiResult raise @common.OptimizeError {
  let n = e_columns.length()
  let mc = d.length()
  let me = f.length()
  let mg = h.length()
  if n <= 0 ||
    mc > n ||
    c_columns.length() != n ||
    g_columns.length() != n ||
    d.any(x => !x.is_finite()) ||
    f.any(x => !x.is_finite()) ||
    h.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP LSEI dimensions or rhs",
    )
  }
  for column in c_columns {
    if column.length() != mc || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP LSEI matrix C")
    }
  }
  for column in e_columns {
    if column.length() != me || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP LSEI matrix E")
    }
  }
  for column in g_columns {
    if column.length() != mg || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP LSEI matrix G")
    }
  }
  let c = [ for column in c_columns => column.copy() ]
  let e = [ for column in e_columns => column.copy() ]
  let g = [ for column in g_columns => column.copy() ]
  let up = Array::make(mc, 0.0)
  let x = Array::make(n, 0.0)
  for i in 0..<mc {
    let row = [ for column in c => column[i] ]
    up[i] = householder(true, i, i + 1, n, row, 0, 1, 0.0, x, 0, 1, 1, 0)
    for j in 0..<n {
      c[j][i] = row[j]
    }
    for other in (i + 1)..<mc {
      let target = [ for column in c => column[other] ]
      ignore(
        householder(false, i, i + 1, n, row, 0, 1, up[i], target, 0, 1, 1, 1),
      )
      for j in 0..<n {
        c[j][other] = target[j]
      }
    }
    for other in 0..<me {
      let target = [ for column in e => column[other] ]
      ignore(
        householder(false, i, i + 1, n, row, 0, 1, up[i], target, 0, 1, 1, 1),
      )
      for j in 0..<n {
        e[j][other] = target[j]
      }
    }
    for other in 0..<mg {
      let target = [ for column in g => column[other] ]
      ignore(
        householder(false, i, i + 1, n, row, 0, 1, up[i], target, 0, 1, 1, 1),
      )
      for j in 0..<n {
        g[j][other] = target[j]
      }
    }
  }
  for i in 0..<mc {
    if c[i][i].abs() < 2.22e-16 {
      return RankDeficientEquality
    }
    let mut dot = 0.0
    for j in 0..<i {
      dot += c[j][i] * x[j]
    }
    x[i] = (d[i] - dot) / c[i][i]
    if !x[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "singular SLSQP LSEI equality",
      )
    }
  }
  let inequality_multipliers = Array::make(mg, 0.0)
  let mut norm : Double? = None
  let free = n - mc
  if free > 0 {
    let reduced_f = [
      for i in 0..<me => {
        let mut dot = 0.0
        for j in 0..<mc {
          dot += e[j][i] * x[j]
        }
        f[i] - dot
      }
    ]
    if reduced_f.any(value => !value.is_finite()) {
      raise @common.OptimizeError::NumericalFailure(
        "SLSQP LSEI objective overflow",
      )
    }
    let reduced_e = [ for j in mc..<n => e[j] ]
    let reduced_g = [ for j in mc..<n => g[j] ]
    if mg == 0 {
      if me == 0 {
        return RankDeficientUnconstrainedObjective
      }
      let result = least_squares_hfti(reduced_e, reduced_f, 2.22e-16.sqrt())
      if result.rank != free {
        return RankDeficientUnconstrainedObjective
      }
      for i in 0..<free {
        x[mc + i] = result.solution[i]
      }
      norm = Some(result.residual_norm)
    } else {
      let reduced_h = [
        for i in 0..<mg => {
          let mut dot = 0.0
          for j in 0..<mc {
            dot += g[j][i] * x[j]
          }
          h[i] - dot
        }
      ]
      if reduced_h.any(value => !value.is_finite()) {
        raise @common.OptimizeError::NumericalFailure(
          "SLSQP LSEI constraint overflow",
        )
      }
      match
        least_squares_inequalities(reduced_e, reduced_f, reduced_g, reduced_h) {
        Incompatible => return Incompatible
        RankDeficient => return RankDeficientInequalityObjective
        IterationLimit => return IterationLimit
        Solution(point, residual, multipliers) => {
          for i in 0..<free {
            x[mc + i] = point[i]
          }
          for i in 0..<mg {
            inequality_multipliers[i] = multipliers[i]
          }
          if mc == 0 {
            norm = Some(residual)
          } else {
            let fixed_norm = nnls_norm(x[:mc])
            let combined = (residual * residual + fixed_norm * fixed_norm).sqrt()
            if !combined.is_finite() {
              raise @common.OptimizeError::NumericalFailure(
                "SLSQP LSEI residual overflow",
              )
            }
            norm = Some(combined)
          }
        }
      }
    }
  }
  if mc == 0 {
    return Solution(x, norm, [], inequality_multipliers)
  }
  let residual = [
    for i in 0..<me => {
      let mut dot = 0.0
      for j in 0..<n {
        dot += e[j][i] * x[j]
      }
      dot - f[i]
    }
  ]
  let gradient = [
    for j in 0..<mc => {
      let mut objective_dot = 0.0
      for i in 0..<me {
        objective_dot += e[j][i] * residual[i]
      }
      let mut constraint_dot = 0.0
      for i in 0..<mg {
        constraint_dot += g[j][i] * inequality_multipliers[i]
      }
      objective_dot - constraint_dot
    }
  ]
  for offset in 0..<mc {
    let i = mc - 1 - offset
    let row = [ for column in c => column[i] ]
    ignore(householder(false, i, i + 1, n, row, 0, 1, up[i], x, 0, 1, 1, 1))
  }
  let equality_multipliers = Array::make(mc, 0.0)
  for offset in 0..<mc {
    let i = mc - 1 - offset
    let mut dot = 0.0
    for j in (i + 1)..<mc {
      dot += c[i][j] * equality_multipliers[j]
    }
    equality_multipliers[i] = (gradient[i] - dot) / c[i][i]
    if !equality_multipliers[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "SLSQP LSEI multiplier overflow",
      )
    }
  }
  Solution(x, norm, equality_multipliers, inequality_multipliers)
}
