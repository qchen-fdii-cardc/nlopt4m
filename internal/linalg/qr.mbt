///|
#derive(Debug)
pub(all) suberror LinearAlgebraError {
  InvalidInput(String)
  Singular
  NonFinite(String)
  NonConvergent
}

///|
fn norm(values : ArrayView[Double]) -> Double {
  let mut scale = 0.0
  for value in values {
    scale = scale.max(value.abs())
  }
  if scale == 0.0 {
    return 0.0
  }
  let mut sum = 0.0
  for value in values {
    let scaled = value / scale
    sum += scaled * scaled
  }
  scale * sum.sqrt()
}

///|
/// Solve a full-column-rank least-squares system using Householder QR.
/// The row-major input and right-hand side are not modified. Singular or
/// numerically rank-deficient systems and non-finite arithmetic are errors.
pub fn least_squares(
  matrix : ArrayView[Array[Double]],
  rhs : ArrayView[Double],
) -> Array[Double] raise LinearAlgebraError {
  let rows = matrix.length()
  if rows == 0 || rhs.length() != rows {
    raise InvalidInput("matrix and right-hand side dimensions differ")
  }
  let columns = matrix[0].length()
  if columns == 0 || rows < columns {
    raise InvalidInput("QR requires a nonempty tall or square matrix")
  }
  let a = []
  for row in matrix {
    if row.length() != columns || row.any(value => !value.is_finite()) {
      raise InvalidInput("matrix must be rectangular and finite")
    }
    a.push(row.copy())
  }
  if rhs.any(value => !value.is_finite()) {
    raise InvalidInput("right-hand side must be finite")
  }
  let b = rhs.to_owned()
  let column_norms = Array::make(columns, 0.0)
  for j in 0..<columns {
    let column = [ for i in 0..<rows => a[i][j] ]
    column_norms[j] = norm(column[:])
    if !column_norms[j].is_finite() {
      raise NonFinite("column norm overflow")
    }
  }
  for k in 0..<columns {
    let tail = [ for i in k..<rows => a[i][k] ]
    let length = norm(tail[:])
    if !length.is_finite() {
      raise NonFinite("QR column norm overflow")
    }
    if length == 0.0 || length <= 1.0e-14 * column_norms[k] {
      raise Singular
    }
    let v = tail.map(value => value / length)
    v[0] += if v[0] >= 0.0 { 1.0 } else { -1.0 }
    let v_norm = norm(v[:])
    for i in 0..<v.length() {
      v[i] /= v_norm
    }
    for j in k..<columns {
      let mut projection = 0.0
      for i in 0..<v.length() {
        projection += v[i] * a[k + i][j]
      }
      if !projection.is_finite() {
        raise NonFinite("QR projection overflow")
      }
      for i in 0..<v.length() {
        a[k + i][j] -= 2.0 * v[i] * projection
        if !a[k + i][j].is_finite() {
          raise NonFinite("QR update overflow")
        }
      }
    }
    let mut projection = 0.0
    for i in 0..<v.length() {
      projection += v[i] * b[k + i]
    }
    if !projection.is_finite() {
      raise NonFinite("right-hand side projection overflow")
    }
    for i in 0..<v.length() {
      b[k + i] -= 2.0 * v[i] * projection
      if !b[k + i].is_finite() {
        raise NonFinite("right-hand side update overflow")
      }
    }
  }
  let result = Array::make(columns, 0.0)
  for index in 0..<columns {
    let i = columns - index - 1
    let mut residual = b[i]
    for j in (i + 1)..<columns {
      residual -= a[i][j] * result[j]
    }
    result[i] = residual / a[i][i]
    if !result[i].is_finite() {
      raise NonFinite("triangular solve overflow")
    }
  }
  result
}
