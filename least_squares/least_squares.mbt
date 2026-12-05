///|
priv struct ResidualEvaluation {
  residual : Array[Double]
  scaled_jacobian : Array[Array[Double]]
  scales : Array[Double]
  gradient : Array[Double]
  gradient_norm : Double
  value : Double
}

///|
fn evaluate_residuals(
  objective : (ArrayView[Double]) -> (Array[Double], Array[Array[Double]]) raise,
  x : ArrayView[Double],
  expected_rows : Int32?,
) -> ResidualEvaluation raise {
  let (residual, jacobian) = objective(x)
  let m = residual.length()
  let n = x.length()
  if m == 0 ||
    jacobian.length() != m ||
    (expected_rows is Some(expected) && m != expected) {
    raise OptimizeError::InvalidEvaluation(
      "residual and Jacobian dimensions must match",
    )
  }
  if residual.any(value => !value.is_finite()) {
    raise OptimizeError::InvalidEvaluation("residuals must be finite")
  }
  for row in jacobian {
    if row.length() != n || row.any(value => !value.is_finite()) {
      raise OptimizeError::InvalidEvaluation(
        "Jacobian must have finite rows matching x",
      )
    }
  }
  let residual_norm = gradient_norm(residual[:])
  let value = 0.5 * residual_norm * residual_norm
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("least-squares objective overflow")
  }
  let scales = []
  for j in 0..<n {
    let column = [ for i in 0..<m => jacobian[i][j] ]
    let scale = gradient_norm(column[:])
    if !scale.is_finite() {
      raise OptimizeError::NumericalFailure("Jacobian column norm overflow")
    }
    scales.push(if scale == 0.0 { 1.0 } else { scale })
  }
  let scaled_jacobian = jacobian.map(row => {
    row.mapi((j, element) => element / scales[j])
  })
  let gradient = [
    for j in 0..<n => {
      let mut sum = 0.0
      for i in 0..<m {
        sum += scaled_jacobian[i][j] * residual[i]
      }
      sum
    }
  ]
  let norm = gradient_norm(gradient[:])
  if !norm.is_finite() || gradient.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("least-squares gradient overflow")
  }
  {
    residual: residual.copy(),
    scaled_jacobian,
    scales,
    gradient,
    gradient_norm: norm,
    value,
  }
}

///|
/// Minimize half the squared residual norm with adaptive damped QR steps.
/// The callback returns a nonempty residual vector and a row-major Jacobian
/// with one row per residual and one column per variable. Both are evaluated
/// together on every trial, including rejected trials.
///
/// The reported gradient norm is column-scaled stationarity. Convergence
/// does not imply zero residual or a global minimum. Callback errors propagate.
///
/// ```mbt check
/// test {
///   let result = @least_squares.levenberg_marquardt(
///     x => ([x[0] - 1.0, 2.0 * x[0] - 2.0], [[1.0], [2.0]]),
///     [0.0],
///   )
///   assert_true(result.termination is GradientTolerance)
///   assert_true((result.x[0] - 1.0).abs() < 1.0e-5)
/// }
/// ```
pub fn levenberg_marquardt(
  objective : (ArrayView[Double]) -> (Array[Double], Array[Array[Double]]) raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 5000,
  max_evaluations~ : Int32 = 10000,
  initial_damping~ : Double = 1.0e-3,
  minimum_damping~ : Double = 1.0e-15,
  acceptance_ratio~ : Double = 1.0e-4,
  max_damping_trials~ : Int32 = 40,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> Solution raise {
  if initial.is_empty() || initial.any(value => !value.is_finite()) {
    raise OptimizeError::InvalidInput(
      "initial point must be finite and nonempty",
    )
  }
  if !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    !initial_damping.is_finite() ||
    !minimum_damping.is_finite() ||
    minimum_damping <= 0.0 ||
    initial_damping < minimum_damping ||
    !acceptance_ratio.is_finite() ||
    acceptance_ratio < 0.0 ||
    acceptance_ratio >= 1.0 ||
    max_damping_trials < 1 {
    raise OptimizeError::InvalidInput("invalid least-squares options")
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let n = initial.length()
  let mut x = initial.to_owned()
  let mut current = evaluate_residuals(objective, x[:], None)
  let m = current.residual.length()
  if m > 2147483647 - n {
    raise OptimizeError::InvalidInput("augmented Jacobian dimensions overflow")
  }
  let mut evaluations = 1
  let mut iterations = 0
  let mut damping = initial_damping
  let mut stagnation : Termination? = None
  for ;; {
    let termination : Termination? = if current.gradient_norm <=
      gradient_tolerance {
      Some(GradientTolerance)
    } else if iterations >= max_iterations {
      Some(MaxIterations)
    } else if evaluations >= max_evaluations {
      Some(MaxEvaluations)
    } else {
      stagnation
    }
    if termination is Some(termination) {
      return {
        x,
        value: current.value,
        gradient_norm: current.gradient_norm,
        iterations,
        evaluations,
        termination,
      }
    }
    let mut growth = 2.0
    let mut accepted = false
    for _ in 0..<max_damping_trials {
      if evaluations >= max_evaluations {
        return {
          x,
          value: current.value,
          gradient_norm: current.gradient_norm,
          iterations,
          evaluations,
          termination: MaxEvaluations,
        }
      }
      let augmented = current.scaled_jacobian.map(row => row.copy())
      let rhs = current.residual.map(value => -value)
      let diagonal = damping.sqrt()
      for i in 0..<n {
        augmented.push(
          [
            for j in 0..<n => if i == j { diagonal } else { 0.0 }
          ],
        )
        rhs.push(0.0)
      }
      let scaled_step = @linalg.least_squares(augmented[:], rhs[:]) catch {
        error =>
          raise OptimizeError::NumericalFailure(
            "least-squares QR failed: \{Repr(error)}",
          )
      }
      let candidate = x.mapi((i, coordinate) => {
        coordinate + scaled_step[i] / current.scales[i]
      })
      if candidate.any(value => !value.is_finite()) {
        raise OptimizeError::NumericalFailure("least-squares trial overflow")
      }
      if candidate == x {
        raise OptimizeError::NumericalFailure(
          "least-squares step cannot be represented",
        )
      }
      let trial = evaluate_residuals(objective, candidate[:], Some(m))
      evaluations += 1
      let model = current.scaled_jacobian.map(row => dot(row[:], scaled_step[:]))
      let model_norm = gradient_norm(model[:])
      let predicted = -dot(current.gradient[:], scaled_step[:]) -
        0.5 * model_norm * model_norm
      if !predicted.is_finite() {
        raise OptimizeError::NumericalFailure("least-squares model overflow")
      }
      let ratio = if predicted > 0.0 {
        (current.value - trial.value) / predicted
      } else {
        -1.0
      }
      if !ratio.is_finite() {
        raise OptimizeError::NumericalFailure(
          "least-squares reduction ratio overflow",
        )
      }
      if ratio > acceptance_ratio && trial.value < current.value {
        stagnation = if trial.gradient_norm <= gradient_tolerance ||
          iterations + 1 >= max_iterations ||
          evaluations >= max_evaluations {
          None
        } else {
          stagnation_reason(
            x[:],
            current.value,
            candidate[:],
            trial.value,
            step_tolerance,
            value_tolerance,
          )
        }
        x = candidate
        current = trial
        let multiplier = if ratio >= 1.0 {
          1.0 / 3.0
        } else {
          let t = 2.0 * ratio - 1.0
          (1.0 - t * t * t).max(1.0 / 3.0)
        }
        damping = (damping * multiplier).max(minimum_damping)
        if !damping.is_finite() {
          raise OptimizeError::NumericalFailure(
            "least-squares damping overflow",
          )
        }
        iterations += 1
        accepted = true
        break
      }
      damping *= growth
      growth *= 2.0
      if !damping.is_finite() || !growth.is_finite() {
        raise OptimizeError::NumericalFailure("least-squares damping overflow")
      }
    }
    if !accepted {
      raise OptimizeError::NumericalFailure(
        "least-squares damping trials exhausted",
      )
    }
  }
}
