///|
fn projected_gradient_at(
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> Array[Double] {
  gradient.mapi((i, g) => {
    if (x[i] <= lower[i] && g > 0.0) || (x[i] >= upper[i] && g < 0.0) {
      0.0
    } else {
      g
    }
  })
}

///|
/// Minimize a differentiable function on a finite box using projected
/// gradient descent and Armijo backtracking. The callback provides both the
/// value and gradient. Fixed coordinates are supported.
///
/// `gradient_norm` is the norm of the gradient projected onto feasible
/// coordinate directions; `GradientTolerance` means first-order stationarity,
/// not necessarily a minimum. This method is not L-BFGS-B.
///
/// ```mbt check
/// test {
///   let result = @nlopt4m.projected_gradient(
///     x => ((x[0] - 2.0) * (x[0] - 2.0), [2.0 * (x[0] - 2.0)]),
///     [0.0],
///     [-1.0],
///     [1.0],
///   )
///   assert_eq(result.x, [1.0])
///   assert_true(result.termination is GradientTolerance)
/// }
/// ```
pub fn projected_gradient(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 5000,
  max_evaluations~ : Int32 = 10000,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> Solution raise {
  if !gradient_tolerance.is_finite() || gradient_tolerance <= 0.0 {
    raise OptimizeError::InvalidInput(
      "gradient tolerance must be positive and finite",
    )
  }
  if max_iterations < 0 || max_evaluations < 1 {
    raise OptimizeError::InvalidInput("invalid iteration or evaluation limit")
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let (lo, hi, _) = validate_box(initial, lower, upper)
  let mut x = initial.to_owned()
  let (initial_value, initial_gradient, _) = evaluate(objective, x[:])
  let mut value = initial_value
  let mut gradient = initial_gradient
  let mut projected = projected_gradient_at(x[:], gradient[:], lo[:], hi[:])
  let mut norm = gradient_norm(projected[:])
  let mut iterations = 0
  let mut evaluations = 1
  let mut stagnation : Termination? = None
  for ;; {
    let termination = if norm <= gradient_tolerance {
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
        value,
        gradient_norm: norm,
        iterations,
        evaluations,
        termination,
      }
    }
    let mut step = 1.0
    let mut accepted = false
    for _ in 0..<64 {
      if evaluations >= max_evaluations {
        return {
          x,
          value,
          gradient_norm: norm,
          iterations,
          evaluations,
          termination: MaxEvaluations,
        }
      }
      let candidate = x.mapi((i, coordinate) => {
        let displacement = -step * projected[i]
        if displacement < lo[i] - coordinate {
          lo[i]
        } else if displacement > hi[i] - coordinate {
          hi[i]
        } else {
          (coordinate + displacement).clamp(min=lo[i], max=hi[i])
        }
      })
      if candidate == x {
        raise OptimizeError::LineSearchFailed
      }
      let mut decrease = 0.0
      for i in 0..<x.length() {
        decrease += gradient[i] * (x[i] - candidate[i])
      }
      if !decrease.is_finite() || decrease <= 0.0 {
        raise OptimizeError::NumericalFailure(
          "projected descent slope is not representable",
        )
      }
      let (trial_value, trial_gradient, _) = evaluate(objective, candidate[:])
      evaluations += 1
      if trial_value < value && trial_value <= value - 1.0e-4 * decrease {
        let next_projected = projected_gradient_at(
          candidate[:],
          trial_gradient[:],
          lo[:],
          hi[:],
        )
        let next_norm = gradient_norm(next_projected[:])
        stagnation = if next_norm <= gradient_tolerance ||
          iterations + 1 >= max_iterations ||
          evaluations >= max_evaluations {
          None
        } else {
          stagnation_reason(
            x[:],
            value,
            candidate[:],
            trial_value,
            step_tolerance,
            value_tolerance,
          )
        }
        x = candidate
        value = trial_value
        gradient = trial_gradient
        projected = next_projected
        norm = next_norm
        iterations += 1
        accepted = true
        break
      }
      step *= 0.5
    }
    if !accepted {
      raise OptimizeError::LineSearchFailed
    }
  }
}
