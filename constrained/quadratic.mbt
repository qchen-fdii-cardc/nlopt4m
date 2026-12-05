///|
/// A quadratic-program result. Multipliers use the convention
/// `L = f - mu * (A x - b)`.
#derive(Debug)
pub(all) struct QuadraticSolution {
  solution : Solution
  equality_multipliers : Array[Double]
  inequality_multipliers : Array[Double]
  constraint_violation : Double
}

///|
/// Solve a dense, convex equality-constrained quadratic program:
/// minimize `x' H x / 2 + c' x` subject to `A x = b`.
///
/// The symmetric positive-semidefinite Hessian and constraint rows must be
/// finite and dimensionally consistent. Consistent redundant constraints and
/// singular systems use a minimum-norm KKT solve. An inconsistent or
/// numerically unsolvable KKT system raises an error.
///
/// ```mbt check
/// test {
///   let result = @constrained.equality_constrained_quadratic(
///     [[1.0, 0.0], [0.0, 1.0]],
///     [-2.0, -4.0],
///     [[1.0, 1.0]],
///     [3.0],
///   )
///   assert_true(result.solution.termination is KktTolerance)
///   assert_true(
///     (result.solution.x[0] + result.solution.x[1] - 3.0).abs() < 1.0e-8,
///   )
/// }
/// ```
pub fn equality_constrained_quadratic(
  hessian : ArrayView[Array[Double]],
  linear : ArrayView[Double],
  equalities : ArrayView[Array[Double]],
  equality_rhs : ArrayView[Double],
) -> QuadraticSolution raise OptimizeError {
  equality_quadratic_inner(
    hessian,
    linear,
    equalities,
    equality_rhs,
    allow_indefinite=false,
  )
}

///|
fn equality_quadratic_inner(
  hessian : ArrayView[Array[Double]],
  linear : ArrayView[Double],
  equalities : ArrayView[Array[Double]],
  equality_rhs : ArrayView[Double],
  allow_indefinite~ : Bool,
) -> QuadraticSolution raise OptimizeError {
  validate_quadratic(
    hessian,
    linear,
    equalities,
    equality_rhs,
    allow_indefinite~,
  )
  let n = linear.length()
  let m = equality_rhs.length()
  let scales = equalities.map(row => {
    let length = gradient_norm(row[:])
    if length == 0.0 {
      1.0
    } else {
      length
    }
  })
  if scales.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("constraint row norm overflow")
  }
  let size = n + m
  let system : Array[Array[Double]] = [
    for i in 0..<size => {
      [
        for j in 0..<size => {
          if i < n && j < n {
            0.5 * hessian[i][j] + 0.5 * hessian[j][i]
          } else if i < n {
            -equalities[j - n][i] / scales[j - n]
          } else if j < n {
            equalities[i - n][j] / scales[i - n]
          } else {
            0.0
          }
        }
      ]
    }
  ]
  let rhs = linear.map(value => -value)
  for i in 0..<m {
    rhs.push(equality_rhs[i] / scales[i])
  }
  if rhs.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("scaled constraint overflow")
  }
  let answer = @linalg.pseudoinverse_solve(system[:], rhs[:]) catch {
    error =>
      raise OptimizeError::NumericalFailure(
        "quadratic KKT solve failed: \{Repr(error)}",
      )
  }
  let residual = system.mapi((i, row) => dot(row[:], answer[:]) - rhs[i])
  let residual_norm = gradient_norm(residual[:])
  let rhs_norm = gradient_norm(rhs[:])
  if !residual_norm.is_finite() ||
    !rhs_norm.is_finite() ||
    residual_norm > 1.0e-7 * (1.0 + rhs_norm) {
    raise OptimizeError::NumericalFailure(
      "quadratic KKT system is inconsistent or singular",
    )
  }
  let x = answer[:n].to_owned()
  let multipliers = answer[n:].mapi((i, value) => value / scales[i])
  if multipliers.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("quadratic multiplier overflow")
  }
  let hx = [
    for i in 0..<n => {
      let mut sum = 0.0
      for j in 0..<n {
        sum += (0.5 * hessian[i][j] + 0.5 * hessian[j][i]) * x[j]
      }
      sum
    }
  ]
  let value = 0.5 * dot(x[:], hx[:]) + dot(linear, x[:])
  let mut violation = 0.0
  for i in 0..<m {
    violation = violation.max(
      (dot(equalities[i][:], x[:]) - equality_rhs[i]).abs(),
    )
  }
  let stationarity = gradient_norm(residual[:n])
  if !value.is_finite() || !violation.is_finite() || !stationarity.is_finite() {
    raise OptimizeError::NumericalFailure("quadratic result is not finite")
  }
  {
    solution: {
      x,
      value,
      gradient_norm: stationarity,
      iterations: 1,
      evaluations: 1,
      termination: KktTolerance,
    },
    equality_multipliers: multipliers,
    inequality_multipliers: [],
    constraint_violation: violation,
  }
}

///|
fn validate_quadratic(
  hessian : ArrayView[Array[Double]],
  linear : ArrayView[Double],
  equalities : ArrayView[Array[Double]],
  equality_rhs : ArrayView[Double],
  allow_indefinite~ : Bool = false,
) -> Unit raise OptimizeError {
  let n = linear.length()
  let m = equality_rhs.length()
  if n == 0 ||
    hessian.length() != n ||
    equalities.length() != m ||
    m > 2147483647 - n ||
    linear.any(value => !value.is_finite()) ||
    equality_rhs.any(value => !value.is_finite()) {
    raise OptimizeError::InvalidInput(
      "invalid quadratic program dimensions or coefficients",
    )
  }
  for row in hessian {
    if row.length() != n || row.any(value => !value.is_finite()) {
      raise OptimizeError::InvalidInput("Hessian must be finite and square")
    }
  }
  for row in equalities {
    if row.length() != n || row.any(value => !value.is_finite()) {
      raise OptimizeError::InvalidInput(
        "constraint rows must be finite and match x",
      )
    }
  }
  let eigenvalues = @linalg.symmetric_eigenvalues(hessian) catch {
    @linalg.LinearAlgebraError::InvalidInput(_) =>
      raise OptimizeError::InvalidInput("Hessian must be symmetric")
    error =>
      raise OptimizeError::NumericalFailure(
        "Hessian eigensolve failed: \{Repr(error)}",
      )
  }
  let mut hessian_scale = 0.0
  for row in hessian {
    for element in row {
      hessian_scale = hessian_scale.max(element.abs())
    }
  }
  let tolerance = 1.0e-10 * hessian_scale
  if !allow_indefinite && eigenvalues.any(value => value < -tolerance) {
    raise OptimizeError::InvalidInput("Hessian must be positive semidefinite")
  }
}
