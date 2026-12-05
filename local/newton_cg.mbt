///|
/// A matrix-free Newton-CG result, including the number of Hessian-vector
/// products. Objective evaluation budgets do not include these products.
#derive(Debug)
pub(all) struct NewtonCgSolution {
  solution : Solution
  hessian_products : Int32
}

///|
fn truncated_newton_direction(
  product : (ArrayView[Double], ArrayView[Double]) -> Array[Double] raise,
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  cg_tolerance : Double,
  max_cg_iterations : Int32,
  products : Ref[Int32],
) -> Array[Double] raise {
  let residual = gradient.to_owned()
  let mut direction = residual.map(value => -value)
  let step = Array::make(x.length(), 0.0)
  let initial_norm = gradient_norm(gradient)
  let mut squared = initial_norm * initial_norm
  if !squared.is_finite() || squared <= 0.0 {
    raise OptimizeError::NumericalFailure(
      "Newton-CG residual is not representable",
    )
  }
  for iteration in 0..<max_cg_iterations.min(x.length()) {
    let hd = checked_hessian_product(product, x, direction[:], products)
    let curvature = dot(direction[:], hd[:])
    if !curvature.is_finite() {
      raise OptimizeError::NumericalFailure("Newton-CG curvature overflow")
    }
    if curvature <= 0.0 {
      return if iteration == 0 { gradient.map(value => -value) } else { step }
    }
    let alpha = squared / curvature
    if !alpha.is_finite() {
      raise OptimizeError::NumericalFailure("Newton-CG step overflow")
    }
    for i in 0..<x.length() {
      step[i] += alpha * direction[i]
      residual[i] += alpha * hd[i]
    }
    if step.any(value => !value.is_finite()) ||
      residual.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure("Newton-CG vector overflow")
    }
    let norm = gradient_norm(residual[:])
    if !norm.is_finite() {
      raise OptimizeError::NumericalFailure("Newton-CG residual overflow")
    }
    if norm <= cg_tolerance * initial_norm {
      return step
    }
    let next_squared = norm * norm
    let beta = next_squared / squared
    if !next_squared.is_finite() || !beta.is_finite() {
      raise OptimizeError::NumericalFailure("Newton-CG recurrence overflow")
    }
    direction = residual.mapi((i, value) => -value + beta * direction[i])
    squared = next_squared
  }
  step
}

///|
/// Minimize a smooth unbounded function using truncated matrix-free Newton-CG
/// and Armijo backtracking by default, optionally using strong Wolfe. The second callback returns `H(x) * direction` and
/// must represent a symmetric linear operator at each point. Nonpositive inner
/// curvature truncates CG; the outer method still requires a descent step.
///
/// Hessian-vector products do not consume the objective evaluation budget.
///
/// ```mbt check
/// test {
///   let result = @local.newton_cg(
///     x => (x[0] * x[0], [2.0 * x[0]]),
///     (_, v) => [2.0 * v[0]],
///     [3.0],
///   )
///   assert_true(result.solution.termination is GradientTolerance)
/// }
/// ```
pub fn newton_cg(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  hessian_vector : (ArrayView[Double], ArrayView[Double]) -> Array[Double] raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 5000,
  max_evaluations~ : Int32 = 10000,
  cg_tolerance~ : Double = 0.1,
  max_cg_iterations~ : Int32 = 100,
  line_search~ : LineSearch = Armijo,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> NewtonCgSolution raise {
  if initial.is_empty() ||
    initial.any(value => !value.is_finite()) ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    !cg_tolerance.is_finite() ||
    cg_tolerance <= 0.0 ||
    cg_tolerance >= 1.0 ||
    max_cg_iterations < 1 {
    raise OptimizeError::InvalidInput(
      "invalid Newton-CG options or initial point",
    )
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let mut x = initial.to_owned()
  let (initial_value, initial_gradient, initial_norm) = evaluate(
    objective,
    x[:],
  )
  let mut value = initial_value
  let mut gradient = initial_gradient
  let mut norm = initial_norm
  let mut evaluations = 1
  let mut iterations = 0
  let mut stagnation : Termination? = None
  let products = Ref(0)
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
        solution: {
          x,
          value,
          gradient_norm: norm,
          iterations,
          evaluations,
          termination,
        },
        hessian_products: products.val,
      }
    }
    let mut direction = truncated_newton_direction(
      hessian_vector,
      x[:],
      gradient[:],
      cg_tolerance,
      max_cg_iterations,
      products,
    )
    let mut slope = -dot(gradient[:], direction[:])
    if !slope.is_finite() || slope <= 0.0 {
      direction = gradient.map(value => -value)
      slope = norm * norm
    }
    if !slope.is_finite() || slope <= 0.0 {
      raise OptimizeError::NumericalFailure(
        "Newton-CG descent slope is not representable",
      )
    }
    let count = Ref(evaluations)
    let trial = local_line_search(
      objective,
      x[:],
      value,
      gradient[:],
      direction[:],
      slope,
      line_search,
      count,
      max_evaluations,
    )
    evaluations = count.val
    guard trial is Some((candidate, trial_value, trial_gradient, trial_norm)) else {
      return {
        solution: {
          x,
          value,
          gradient_norm: norm,
          iterations,
          evaluations,
          termination: MaxEvaluations,
        },
        hessian_products: products.val,
      }
    }
    stagnation = if trial_norm <= gradient_tolerance ||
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
    norm = trial_norm
    iterations += 1
  }
}
