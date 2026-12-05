///|
/// A matrix-free trust-region result and its Hessian-vector product count.
#derive(Debug)
pub(all) struct TrustRegionCgSolution {
  solution : Solution
  hessian_products : Int32
  radius : Double
}

///|
/// Why a Steihaug quadratic-model solve stopped.
#derive(Debug, Eq)
pub(all) enum SteihaugTermination {
  ResidualTolerance
  Boundary
  NegativeCurvature
  MaxIterations
}

///|
/// Approximate trust-region step and model value.
#derive(Debug)
pub(all) struct SteihaugStep {
  step : Array[Double]
  value : Double
  iterations : Int32
  hessian_products : Int32
  termination : SteihaugTermination
}

///|
fn checked_hessian_product(
  product : (ArrayView[Double], ArrayView[Double]) -> Array[Double] raise,
  x : ArrayView[Double],
  direction : ArrayView[Double],
  count : Ref[Int32],
) -> Array[Double] raise {
  if count.val == 2147483647 {
    raise OptimizeError::NumericalFailure("Hessian product count overflow")
  }
  let result = product(x, direction)
  count.val += 1
  if result.length() != x.length() || result.any(value => !value.is_finite()) {
    raise OptimizeError::InvalidEvaluation(
      "Hessian-vector product must be finite and match x",
    )
  }
  result
}

///|
fn trust_boundary(
  point : ArrayView[Double],
  direction : ArrayView[Double],
  radius : Double,
) -> (Array[Double], Double) raise OptimizeError {
  let direction_norm = gradient_norm(direction)
  if !direction_norm.is_finite() || direction_norm == 0.0 {
    raise OptimizeError::NumericalFailure(
      "trust-region boundary direction is invalid",
    )
  }
  let normalized_point = point.map(value => value / radius)
  let unit_direction = direction.map(value => value / direction_norm)
  let projection = dot(normalized_point[:], unit_direction[:])
  let remaining = (1.0 - dot(normalized_point[:], normalized_point[:])).max(0.0)
  let root = (projection * projection + remaining).sqrt()
  let distance = if projection > 0.0 {
    remaining / (root + projection)
  } else {
    root - projection
  }
  let result = point.mapi((i, value) => {
    value + radius * (distance * unit_direction[i])
  })
  let ratio = radius / direction_norm
  let tau = if ratio.is_finite() {
    ratio * distance
  } else {
    radius * (distance / direction_norm)
  }
  if !distance.is_finite() ||
    !tau.is_finite() ||
    result.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("trust-region boundary overflow")
  }
  (result, tau)
}

///|
fn steihaug_step(
  product : (ArrayView[Double], ArrayView[Double]) -> Array[Double] raise,
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  radius : Double,
  cg_tolerance : Double,
  max_cg_iterations : Int32,
  count : Ref[Int32],
) -> (Array[Double], Array[Double], SteihaugTermination, Int32) raise {
  let step = Array::make(x.length(), 0.0)
  let hstep = Array::make(x.length(), 0.0)
  let residual = gradient.to_owned()
  let mut direction = residual.map(value => -value)
  let initial_norm = gradient_norm(gradient)
  let mut squared = initial_norm * initial_norm
  if !squared.is_finite() || squared <= 0.0 {
    raise OptimizeError::NumericalFailure(
      "trust-region residual is not representable",
    )
  }
  let limit = max_cg_iterations.min(x.length())
  for iteration in 1..<=limit {
    let hd = checked_hessian_product(product, x, direction[:], count)
    let curvature = dot(direction[:], hd[:])
    if !curvature.is_finite() {
      raise OptimizeError::NumericalFailure("trust-region curvature overflow")
    }
    if curvature <= 0.0 {
      let (positive_step, positive_tau) = trust_boundary(
        step[:],
        direction[:],
        radius,
      )
      let opposite = direction.map(value => -value)
      let (negative_step, negative_distance) = trust_boundary(
        step[:],
        opposite[:],
        radius,
      )
      let negative_tau = -negative_distance
      let slope = dot(gradient, direction[:]) + dot(hstep[:], direction[:])
      let positive_change = positive_tau * slope +
        0.5 * positive_tau * (positive_tau * curvature)
      let negative_change = negative_tau * slope +
        0.5 * negative_tau * (negative_tau * curvature)
      if !positive_change.is_finite() || !negative_change.is_finite() {
        raise OptimizeError::NumericalFailure("trust-region model overflow")
      }
      let (boundary, tau) = if negative_change < positive_change {
        (negative_step, negative_tau)
      } else {
        (positive_step, positive_tau)
      }
      let boundary_hstep = hstep.mapi((i, value) => value + tau * hd[i])
      return (boundary, boundary_hstep, NegativeCurvature, iteration)
    }
    let alpha = squared / curvature
    if !alpha.is_finite() {
      raise OptimizeError::NumericalFailure("trust-region CG step overflow")
    }
    let candidate = step.mapi((i, value) => value + alpha * direction[i])
    if candidate.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure("trust-region CG vector overflow")
    }
    let step_norm = gradient_norm(candidate[:])
    if !step_norm.is_finite() {
      raise OptimizeError::NumericalFailure("trust-region step norm overflow")
    }
    if step_norm >= radius {
      let (boundary, tau) = trust_boundary(step[:], direction[:], radius)
      let boundary_hstep = hstep.mapi((i, value) => value + tau * hd[i])
      return (boundary, boundary_hstep, Boundary, iteration)
    }
    for i in 0..<x.length() {
      step[i] = candidate[i]
      residual[i] += alpha * hd[i]
      hstep[i] += alpha * hd[i]
    }
    let norm = gradient_norm(residual[:])
    if !norm.is_finite() {
      raise OptimizeError::NumericalFailure("trust-region residual overflow")
    }
    if norm <= cg_tolerance * initial_norm {
      return (step, hstep, ResidualTolerance, iteration)
    }
    let next_squared = norm * norm
    let beta = next_squared / squared
    if !next_squared.is_finite() || !beta.is_finite() {
      raise OptimizeError::NumericalFailure("trust-region recurrence overflow")
    }
    direction = residual.mapi((i, value) => -value + beta * direction[i])
    squared = next_squared
  }
  (step, hstep, MaxIterations, limit)
}

///|
/// Approximately minimize `g'p + p'Hp/2` within a Euclidean trust region.
/// The callback applies a symmetric Hessian to a direction. The reported
/// product count equals the number of inner iterations. A zero gradient
/// returns zero without probing for negative curvature.
///
/// ```mbt check
/// test {
///   let result = @local.steihaug([2.0], 1.0, v => [v[0]])
///   assert_eq(result.step, [-1.0])
///   assert_true(result.termination is Boundary)
/// }
/// ```
pub fn steihaug(
  gradient : ArrayView[Double],
  radius : Double,
  hessian_vector : (ArrayView[Double]) -> Array[Double] raise,
  relative_tolerance~ : Double = 0.1,
  max_iterations~ : Int32 = 100,
) -> SteihaugStep raise {
  if gradient.is_empty() ||
    gradient.any(v => !v.is_finite()) ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    !relative_tolerance.is_finite() ||
    relative_tolerance <= 0.0 ||
    relative_tolerance >= 1.0 ||
    max_iterations < 1 {
    raise OptimizeError::InvalidInput("invalid Steihaug arguments")
  }
  let norm = gradient_norm(gradient)
  if !norm.is_finite() {
    raise OptimizeError::NumericalFailure("Steihaug gradient norm overflow")
  }
  if norm == 0.0 {
    return {
      step: Array::make(gradient.length(), 0.0),
      value: 0.0,
      iterations: 0,
      hessian_products: 0,
      termination: ResidualTolerance,
    }
  }
  let count = Ref(0)
  let product = (_, direction) => hessian_vector(direction)
  let (step, hs, termination, iterations) = steihaug_step(
    product, gradient, gradient, radius, relative_tolerance, max_iterations, count,
  )
  let value = dot(gradient, step[:]) + 0.5 * dot(step[:], hs[:])
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("Steihaug model value overflow")
  }
  { step, value, iterations, hessian_products: count.val, termination, }
}

///|
/// Minimize a smooth unbounded function using a matrix-free Steihaug-CG
/// trust region. The Hessian-vector callback must be a symmetric linear
/// operator at each point. Rejected trials count as iterations and consume
/// the objective budget.
///
/// ```mbt check
/// test {
///   let result = @local.trust_region_cg(
///     x => (x[0] * x[0], [2.0 * x[0]]),
///     (_, v) => [2.0 * v[0]],
///     [3.0],
///   )
///   assert_true(result.solution.termination is GradientTolerance)
/// }
/// ```
pub fn trust_region_cg(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  hessian_vector : (ArrayView[Double], ArrayView[Double]) -> Array[Double] raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 5000,
  max_evaluations~ : Int32 = 10000,
  initial_radius~ : Double = 1.0,
  max_radius~ : Double = 1000.0,
  acceptance_ratio~ : Double = 0.1,
  cg_tolerance~ : Double = 0.1,
  max_cg_iterations~ : Int32 = 100,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> TrustRegionCgSolution raise {
  if initial.is_empty() ||
    initial.any(value => !value.is_finite()) ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    !initial_radius.is_finite() ||
    initial_radius <= 0.0 ||
    !max_radius.is_finite() ||
    max_radius < initial_radius ||
    !acceptance_ratio.is_finite() ||
    acceptance_ratio < 0.0 ||
    acceptance_ratio >= 0.25 ||
    !cg_tolerance.is_finite() ||
    cg_tolerance <= 0.0 ||
    cg_tolerance >= 1.0 ||
    max_cg_iterations < 1 {
    raise OptimizeError::InvalidInput(
      "invalid trust-region options or initial point",
    )
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let products = Ref(0)
  let (solution, radius) = trust_region_run(
    objective,
    initial,
    gradient_tolerance,
    max_iterations,
    max_evaluations,
    initial_radius,
    max_radius,
    acceptance_ratio,
    step_tolerance,
    value_tolerance,
    (x, gradient, radius) => {
      let (step, hs, termination, _) = steihaug_step(
        hessian_vector, x, gradient, radius, cg_tolerance, max_cg_iterations, products,
      )
      let predicted = -dot(gradient, step[:]) - 0.5 * dot(step[:], hs[:])
      (
        step,
        predicted,
        termination is Boundary || termination is NegativeCurvature,
      )
    },
  )
  { solution, hessian_products: products.val, radius, }
}

///|
fn trust_region_run(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  gradient_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  initial_radius : Double,
  max_radius : Double,
  acceptance_ratio : Double,
  step_tolerance : Tolerance?,
  value_tolerance : Tolerance?,
  model : (ArrayView[Double], ArrayView[Double], Double) -> (
    Array[Double],
    Double,
    Bool,
  ) raise,
) -> (Solution, Double) raise {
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
  let mut radius = initial_radius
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
      return (
        { x, value, gradient_norm: norm, iterations, evaluations, termination, },
        radius,
      )
    }
    let (step, predicted, boundary) = model(x[:], gradient[:], radius)
    if !predicted.is_finite() || predicted <= 0.0 {
      raise OptimizeError::NumericalFailure(
        "trust-region model has no finite decrease",
      )
    }
    let candidate = x.mapi((i, coordinate) => coordinate + step[i])
    if candidate.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure("trust-region trial overflow")
    }
    if candidate == x {
      raise OptimizeError::NumericalFailure(
        "trust-region step cannot be represented",
      )
    }
    let (trial_value, trial_gradient, trial_norm) = evaluate(
      objective,
      candidate[:],
    )
    evaluations += 1
    let ratio = (value - trial_value) / predicted
    if !ratio.is_finite() {
      raise OptimizeError::NumericalFailure(
        "trust-region reduction ratio overflow",
      )
    }
    if ratio < 0.25 {
      radius *= 0.25
      if radius == 0.0 {
        raise OptimizeError::NumericalFailure("trust-region radius underflow")
      }
    } else if ratio > 0.75 && boundary {
      radius = if radius >= max_radius * 0.5 {
        max_radius
      } else {
        radius * 2.0
      }
    }
    if ratio > acceptance_ratio && trial_value < value {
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
    }
    iterations += 1
  }
}
