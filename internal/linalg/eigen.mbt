///|
/// Eigenvalues of a finite symmetric matrix using cyclic Jacobi rotations.
/// The matrix is not modified. Nonconvergence is reported explicitly.
pub fn symmetric_eigenvalues(
  matrix : ArrayView[Array[Double]],
  max_sweeps~ : Int32 = 100,
) -> Array[Double] raise LinearAlgebraError {
  symmetric_eigen(matrix, max_sweeps~).0
}

///|
/// Eigenvalues and corresponding column eigenvectors of a symmetric matrix.
pub fn symmetric_eigen(
  matrix : ArrayView[Array[Double]],
  max_sweeps~ : Int32 = 100,
) -> (Array[Double], Array[Array[Double]]) raise LinearAlgebraError {
  let n = matrix.length()
  if n == 0 || max_sweeps < 1 {
    raise InvalidInput("invalid symmetric eigensolver dimensions or options")
  }
  let mut scale = 0.0
  for row in matrix {
    if row.length() != n || row.any(value => !value.is_finite()) {
      raise InvalidInput("matrix must be square and finite")
    }
    for value in row {
      scale = scale.max(value.abs())
    }
  }
  let vectors = [
    for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
  ]
  if scale == 0.0 {
    return (Array::make(n, 0.0), vectors)
  }
  let a = matrix.map(row => row.map(value => value / scale))
  for i in 0..<n {
    for j in (i + 1)..<n {
      if (a[i][j] - a[j][i]).abs() > 1.0e-12 {
        raise InvalidInput("matrix must be symmetric")
      }
      let average = 0.5 * a[i][j] + 0.5 * a[j][i]
      a[i][j] = average
      a[j][i] = average
    }
  }
  let mut converged = false
  for _ in 0..<max_sweeps {
    let mut changed = false
    for p in 0..<n {
      for q in (p + 1)..<n {
        let off = a[p][q]
        if off.abs() <= 1.0e-14 {
          continue
        }
        let theta = 0.5 * (a[q][q] - a[p][p]) / off
        let absolute = theta.abs()
        let magnitude = if absolute > 1.0 {
          let inverse = 1.0 / absolute
          inverse / (1.0 + (1.0 + inverse * inverse).sqrt())
        } else {
          1.0 / (absolute + (1.0 + absolute * absolute).sqrt())
        }
        if !magnitude.is_finite() || magnitude == 0.0 {
          raise NonFinite("eigenvalue rotation is not representable")
        }
        let tangent = if theta < 0.0 { -magnitude } else { magnitude }
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt()
        let sine = cosine * tangent
        let left = a[p][p]
        let right = a[q][q]
        a[p][p] = left - tangent * off
        a[q][q] = right + tangent * off
        a[p][q] = 0.0
        a[q][p] = 0.0
        for i in 0..<n {
          let vp = vectors[i][p]
          let vq = vectors[i][q]
          vectors[i][p] = cosine * vp - sine * vq
          vectors[i][q] = sine * vp + cosine * vq
          if i != p && i != q {
            let ip = a[i][p]
            let iq = a[i][q]
            let next_p = cosine * ip - sine * iq
            let next_q = sine * ip + cosine * iq
            a[i][p] = next_p
            a[p][i] = next_p
            a[i][q] = next_q
            a[q][i] = next_q
          }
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
  let values = [ for i in 0..<n => a[i][i] * scale ]
  if values.any(value => !value.is_finite()) {
    raise NonFinite("eigenvalue overflow")
  }
  (values, vectors)
}
