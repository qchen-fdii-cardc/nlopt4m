///|
fn projected_gradient_at(
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  unit_step_mapping : Bool,
) -> Array[Double] {
  gradient.mapi((i, g) => {
    if unit_step_mapping {
      if g >= 0.0 {
        g.min(x[i] - lower[i])
      } else {
        g.max(x[i] - upper[i])
      }
    } else if (x[i] <= lower[i] && g > 0.0) || (x[i] >= upper[i] && g < 0.0) {
      0.0
    } else {
      g
    }
  })
}

///|
/// Euclidean norm of the unit-step gradient mapping `x - project(x - gradient)`
/// for a feasible point in a finite box. Fixed coordinates contribute zero.
///
/// ```mbt check
/// test {
///   let norm = @bounded.projected_gradient_norm([0.9], [-4.0], [0.0], [1.0])
///   assert_true((norm - 0.1).abs() < 1.0e-12)
/// }
/// ```
pub fn projected_gradient_norm(
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> Double raise OptimizeError {
  let (lo, hi, _) = validate_box(x, lower, upper)
  if gradient.length() != x.length() || gradient.any(v => !v.is_finite()) {
    raise OptimizeError::InvalidInput(
      "bounded gradient must match x and be finite",
    )
  }
  let mapping = projected_gradient_at(x, gradient, lo[:], hi[:], true)
  let norm = gradient_norm(mapping[:])
  if !norm.is_finite() {
    raise OptimizeError::NumericalFailure("projected gradient norm overflow")
  }
  norm
}

///|
/// Minimize a differentiable function on a finite box using projected
/// gradient descent and Armijo backtracking. The callback provides both the
/// value and gradient. Fixed coordinates are supported.
///
/// `gradient_norm` is the norm of the gradient projected onto feasible
/// coordinate directions; `GradientTolerance` means first-order stationarity,
/// not necessarily a minimum. This method is not L-BFGS-B.
/// Set `unit_step_mapping=true` to use the norm and direction of the unit-step
/// gradient mapping instead. Set `project_initial=true` to project a finite
/// initial point into the box before its first objective evaluation.
///
/// ```mbt check
/// test {
///   let result = @bounded.projected_gradient(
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
  unit_step_mapping~ : Bool = false,
  project_initial~ : Bool = false,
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
  let starting_point = if project_initial {
    if initial.is_empty() ||
      lower.length() != initial.length() ||
      upper.length() != initial.length() ||
      initial.any(v => !v.is_finite()) ||
      lower.any(v => !v.is_finite()) ||
      upper.any(v => !v.is_finite()) {
      raise OptimizeError::InvalidInput(
        "initial point and finite bounds must have matching dimensions",
      )
    }
    initial.mapi((i, value) => {
      if lower[i] > upper[i] {
        raise OptimizeError::InvalidInput("box bounds must be ordered")
      }
      value.clamp(min=lower[i], max=upper[i])
    })
  } else {
    initial.to_owned()
  }
  let (lo, hi, _) = validate_box(starting_point[:], lower, upper)
  let mut x = starting_point
  let (initial_value, initial_gradient, _) = evaluate(objective, x[:])
  let mut value = initial_value
  let mut gradient = initial_gradient
  let mut projected = projected_gradient_at(
    x[:],
    gradient[:],
    lo[:],
    hi[:],
    unit_step_mapping,
  )
  let mut norm = gradient_norm(projected[:])
  let mut iterations = 0
  let mut evaluations = 1
  let mut stagnation : Termination? = None
  for ;; {
    let termination : Termination? = if norm <= gradient_tolerance {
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
          unit_step_mapping,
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
