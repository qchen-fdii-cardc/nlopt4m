// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct HftiResult {
  solution : Array[Double]
  rank : Int32
  residual_norm : Double
}

///|
/// SLSQP's pivoted, single-right-hand-side least-squares subproblem.
pub fn least_squares_hfti(
  columns : ArrayView[Array[Double]],
  rhs : ArrayView[Double],
  tolerance : Double,
) -> HftiResult raise @common.OptimizeError {
  let m = rhs.length()
  let n = columns.length()
  if n <= 0 ||
    m <= 0 ||
    !tolerance.is_finite() ||
    tolerance < 0.0 ||
    rhs.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP HFTI dimensions or rhs",
    )
  }
  for column in columns {
    if column.length() != m || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP HFTI matrix")
    }
  }
  let a = [ for column in columns => column.copy() ]
  let b = Array::make(m.max(n), 0.0)
  for i in 0..<m {
    b[i] = rhs[i]
  }
  let h = Array::make(n, 0.0)
  let pivots = Array::make(m.min(n), 0)
  let mut hmax = 0.0
  let diagonal = m.min(n)
  for j in 0..<diagonal {
    let mut largest = j
    let mut recompute = j == 0
    if j > 0 {
      for l in j..<n {
        h[l] -= a[l][j - 1] * a[l][j - 1]
        if h[l] > h[largest] {
          largest = l
        }
      }
      if hmax + 0.001 * h[largest] - hmax <= 0.0 {
        recompute = true
      }
    }
    if recompute {
      largest = j
      for l in j..<n {
        h[l] = 0.0
        for i in j..<m {
          h[l] += a[l][i] * a[l][i]
        }
        if !h[l].is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "SLSQP HFTI pivot overflow",
          )
        }
        if h[l] > h[largest] {
          largest = l
        }
      }
      hmax = h[largest]
    }
    pivots[j] = largest
    if largest != j {
      let temp = a[j]
      a[j] = a[largest]
      a[largest] = temp
      h[largest] = h[j]
    }
    let up = householder(true, j, j + 1, m, a[j], 0, 1, h[j], b, 0, 1, 1, 0)
    h[j] = up
    for l in (j + 1)..<n {
      ignore(householder(false, j, j + 1, m, a[j], 0, 1, up, a[l], 0, 1, 1, 1))
    }
    ignore(householder(false, j, j + 1, m, a[j], 0, 1, up, b, 0, 1, 1, 1))
  }
  let mut rank = diagonal
  for j in 0..<diagonal {
    if a[j][j].abs() <= tolerance {
      rank = j
      break
    }
  }
  let residual = nnls_norm(b[rank:m])
  if rank == 0 {
    return { solution: Array::make(n, 0.0), rank, residual_norm: residual, }
  }
  let row_up = Array::make(rank, 0.0)
  if rank < n {
    for offset in 0..<rank {
      let i = rank - 1 - offset
      let row = [ for column in a => column[i] ]
      let up = householder(true, i, rank, n, row, 0, 1, 0.0, b, 0, 1, 1, 0)
      row_up[i] = up
      for column in 0..<n {
        a[column][i] = row[column]
      }
      for previous in 0..<i {
        let target = [ for column in a => column[previous] ]
        ignore(
          householder(false, i, rank, n, row, 0, 1, up, target, 0, 1, 1, 1),
        )
        for column in 0..<n {
          a[column][previous] = target[column]
        }
      }
    }
  }
  for offset in 0..<rank {
    let i = rank - 1 - offset
    let mut dot = 0.0
    for j in (i + 1)..<rank {
      dot += a[j][i] * b[j]
    }
    b[i] = (b[i] - dot) / a[i][i]
    if !b[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "singular SLSQP HFTI system",
      )
    }
  }
  if rank < n {
    for i in rank..<n {
      b[i] = 0.0
    }
    for i in 0..<rank {
      let row = [ for column in a => column[i] ]
      ignore(
        householder(false, i, rank, n, row, 0, 1, row_up[i], b, 0, 1, 1, 1),
      )
    }
  }
  for offset in 0..<diagonal {
    let j = diagonal - 1 - offset
    let l = pivots[j]
    if l != j {
      let temp = b[l]
      b[l] = b[j]
      b[j] = temp
    }
  }
  { solution: b[:n].to_owned(), rank, residual_norm: residual, }
}
