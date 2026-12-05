///|
/// Solve a finite square linear system using checked Householder QR.
/// Inputs are not modified; singular, numerically rank-deficient or
/// insufficiently accurate systems raise a numerical error.
///
/// ```mbt check
/// test {
///   let x = @linear_algebra.solve_dense([[3.0, 1.0], [1.0, 2.0]], [9.0, 8.0])
///   assert_true((x[0] - 2.0).abs() < 1.0e-12)
///   assert_true((x[1] - 3.0).abs() < 1.0e-12)
/// }
/// ```
pub fn solve_dense(
  matrix : ArrayView[Array[Double]],
  rhs : ArrayView[Double],
) -> Array[Double] raise OptimizeError {
  let n = rhs.length()
  if n == 0 ||
    matrix.length() != n ||
    matrix.any(row => row.length() != n || row.any(v => !v.is_finite())) ||
    rhs.any(v => !v.is_finite()) {
    raise OptimizeError::InvalidInput("linear system must be finite and square")
  }
  let result = @linalg.least_squares(matrix, rhs) catch {
    error =>
      raise OptimizeError::NumericalFailure(
        "dense linear solve failed: \{Repr(error)}",
      )
  }
  let residual = matrix.mapi((i, row) => dot(row[:], result[:]) - rhs[i])
  if residual.any(v => !v.is_finite()) {
    raise OptimizeError::NumericalFailure("linear solve residual overflow")
  }
  let residual_norm = gradient_norm(residual[:])
  let rhs_norm = gradient_norm(rhs)
  if !residual_norm.is_finite() ||
    !rhs_norm.is_finite() ||
    residual_norm > 1.0e-7 + 1.0e-7 * rhs_norm {
    raise OptimizeError::NumericalFailure("inaccurate dense linear solve")
  }
  result
}
