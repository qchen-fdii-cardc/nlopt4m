///|
/// Compute a minimum-norm least-squares solution using a one-sided Jacobi
/// singular-value decomposition. Singular values below the relative
/// tolerance are discarded. The inputs are copied and remain unchanged.
pub fn pseudoinverse_solve(
  matrix : ArrayView[Array[Double]],
  rhs : ArrayView[Double],
  relative_tolerance~ : Double = 1.0e-12,
  max_sweeps~ : Int32 = 100,
) -> Array[Double] raise LinearAlgebraError {
  let m = matrix.length()
  if m == 0 ||
    rhs.length() != m ||
    !relative_tolerance.is_finite() ||
    relative_tolerance < 0.0 ||
    relative_tolerance >= 1.0 ||
    max_sweeps < 1 {
    raise InvalidInput("invalid SVD dimensions or options")
  }
  let n = matrix[0].length()
  if n == 0 {
    raise InvalidInput("matrix must have at least one column")
  }
  let mut scale = 0.0
  for row in matrix {
    if row.length() != n || row.any(value => !value.is_finite()) {
      raise InvalidInput("matrix must be rectangular and finite")
    }
    for value in row {
      scale = scale.max(value.abs())
    }
  }
  if rhs.any(value => !value.is_finite()) {
    raise InvalidInput("right-hand side must be finite")
  }
  if scale == 0.0 {
    return Array::make(n, 0.0)
  }
  let a = matrix.map(row => row.map(value => value / scale))
  let vectors = [
    for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
  ]
  let mut converged = false
  for _ in 0..<max_sweeps {
    let mut changed = false
    for p in 0..<n {
      for q in (p + 1)..<n {
        let mut aa = 0.0
        let mut bb = 0.0
        let mut ab = 0.0
        for i in 0..<m {
          aa += a[i][p] * a[i][p]
          bb += a[i][q] * a[i][q]
          ab += a[i][p] * a[i][q]
        }
        if !aa.is_finite() || !bb.is_finite() || !ab.is_finite() {
          raise NonFinite("SVD inner product overflow")
        }
        if aa == 0.0 || bb == 0.0 || ab.abs() <= 1.0e-14 * aa.sqrt() * bb.sqrt() {
          continue
        }
        let theta = 0.5 * (bb - aa) / ab
        let absolute = theta.abs()
        let magnitude = if !theta.is_finite() {
          0.0
        } else if absolute > 1.0 {
          let inverse = 1.0 / absolute
          inverse / (1.0 + (1.0 + inverse * inverse).sqrt())
        } else {
          1.0 / (absolute + (1.0 + absolute * absolute).sqrt())
        }
        if magnitude == 0.0 {
          raise NonFinite("SVD rotation is not representable")
        }
        let tangent = if theta < 0.0 { -magnitude } else { magnitude }
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt()
        let sine = cosine * tangent
        for i in 0..<m {
          let left = a[i][p]
          let right = a[i][q]
          a[i][p] = cosine * left - sine * right
          a[i][q] = sine * left + cosine * right
        }
        for i in 0..<n {
          let left = vectors[i][p]
          let right = vectors[i][q]
          vectors[i][p] = cosine * left - sine * right
          vectors[i][q] = sine * left + cosine * right
        }
        changed = true
      }
    }
    if !changed {
      converged = true
      break
    }
  }
  if !converged {
    raise NonConvergent
  }
  let lengths = [
    for j in 0..<n => {
      let column = [ for i in 0..<m => a[i][j] ]
      norm(column[:])
    }
  ]
  let mut largest = 0.0
  for length in lengths {
    largest = largest.max(length)
  }
  let result = Array::make(n, 0.0)
  for j in 0..<n {
    let length = lengths[j]
    if length > relative_tolerance * largest && length > 0.0 {
      let mut projection = 0.0
      for i in 0..<m {
        projection += a[i][j] / length * rhs[i]
      }
      let coefficient = projection / length / scale
      if !coefficient.is_finite() {
        raise NonFinite("SVD solution overflow")
      }
      for i in 0..<n {
        result[i] += vectors[i][j] * coefficient
      }
    }
  }
  if result.any(value => !value.is_finite()) {
    raise NonFinite("SVD solution overflow")
  }
  result
}
