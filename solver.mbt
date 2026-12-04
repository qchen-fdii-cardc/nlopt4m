///|
/// Why an optimization run stopped. Only `GradientTolerance` is convergence.
#derive(Debug, Eq)
pub(all) enum Termination {
  GradientTolerance
  MaxIterations
  MaxEvaluations
}

///|
/// A completed optimization run. `iterations` counts accepted steps;
/// `evaluations` counts every objective callback, including rejected trials.
#derive(Debug)
pub(all) struct Solution {
  x : Array[Double]
  value : Double
  gradient_norm : Double
  iterations : Int32
  evaluations : Int32
  termination : Termination
}

///|
/// Errors detected by the optimizer; errors raised by callbacks propagate.
#derive(Debug)
pub(all) suberror OptimizeError {
  InvalidInput(String)
  InvalidEvaluation(String)
  NumericalFailure(String)
  LineSearchFailed
}

///|
fn gradient_norm(gradient : ArrayView[Double]) -> Double {
  let mut scale = 0.0
  for g in gradient {
    scale = scale.max(g.abs())
  }
  if scale == 0.0 {
    return 0.0
  }
  let mut sum = 0.0
  for g in gradient {
    let scaled = g / scale
    sum += scaled * scaled
  }
  scale * sum.sqrt()
}

///|
fn evaluate(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  x : ArrayView[Double],
) -> (Double, Array[Double], Double) raise {
  let (value, gradient) = objective(x)
  if !value.is_finite() {
    raise OptimizeError::InvalidEvaluation("objective value must be finite")
  }
  if gradient.length() != x.length() {
    raise OptimizeError::InvalidEvaluation("gradient dimension must match x")
  }
  for g in gradient {
    if !g.is_finite() {
      raise OptimizeError::InvalidEvaluation("gradient must be finite")
    }
  }
  let norm = gradient_norm(gradient[:])
  if !norm.is_finite() {
    raise OptimizeError::NumericalFailure("gradient norm overflow")
  }
  (value, gradient.copy(), norm)
}

///|
/// Minimize a differentiable function using steepest descent and Armijo
/// backtracking. The callback returns the value and analytic gradient at `x`.
/// Initial points and callback results must be finite, and the gradient must
/// have the same dimension as `initial`. Callback errors are propagated.
///
/// The returned point is a copy; `initial` is not modified. A budget exit is
/// not convergence. The method is local and does not handle constraints.
///
/// ```mbt check
/// test {
///   let solution = @nlopt4m.minimize(
///     x => (0.5 * (x[0] - 3.0) * (x[0] - 3.0), [x[0] - 3.0]),
///     [0.0],
///   )
///   assert_true(solution.termination is GradientTolerance)
///   assert_true((solution.x[0] - 3.0).abs() < 1.0e-6)
/// }
/// ```
pub fn minimize(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 5000,
  max_evaluations~ : Int32 = 10000,
) -> Solution raise {
  if initial.is_empty() {
    raise OptimizeError::InvalidInput("initial point must not be empty")
  }
  if !gradient_tolerance.is_finite() || gradient_tolerance <= 0.0 {
    raise OptimizeError::InvalidInput(
      "gradient tolerance must be positive and finite",
    )
  }
  if max_iterations < 0 || max_evaluations < 1 {
    raise OptimizeError::InvalidInput("invalid iteration or evaluation limit")
  }
  for coordinate in initial {
    if !coordinate.is_finite() {
      raise OptimizeError::InvalidInput("initial point must be finite")
    }
  }
  let mut x = initial.to_owned()
  let (initial_value, initial_gradient, initial_norm) = evaluate(
    objective,
    x[:],
  )
  let mut value = initial_value
  let mut gradient = initial_gradient
  let mut norm = initial_norm
  let mut iterations = 0
  let mut evaluations = 1
  for ;; {
    let termination = if norm <= gradient_tolerance {
      Some(GradientTolerance)
    } else if iterations >= max_iterations {
      Some(MaxIterations)
    } else if evaluations >= max_evaluations {
      Some(MaxEvaluations)
    } else {
      None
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
    let slope = norm * norm
    if !slope.is_finite() || slope == 0.0 {
      raise OptimizeError::NumericalFailure(
        "squared gradient norm is not representable",
      )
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
      let candidate = x.mapi((i, coordinate) => coordinate - step * gradient[i])
      if candidate.any(coordinate => !coordinate.is_finite()) {
        raise OptimizeError::NumericalFailure("trial point is not finite")
      }
      if candidate == x {
        raise OptimizeError::LineSearchFailed
      }
      let (trial_value, trial_gradient, trial_norm) = evaluate(
        objective,
        candidate[:],
      )
      evaluations += 1
      if trial_value < value && trial_value <= value - 1.0e-4 * step * slope {
        x = candidate
        value = trial_value
        gradient = trial_gradient
        norm = trial_norm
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
