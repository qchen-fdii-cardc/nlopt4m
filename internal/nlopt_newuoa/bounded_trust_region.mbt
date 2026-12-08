// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct BoundedTrustRegionStep {
  step : Array[Double]
  minimum_curvature : Double
  evaluations : Int32
  mma_stop : @nlopt_mma.UnconstrainedStop
}

///|
/// Solve NLopt NEWUOA's bounded trust-region subproblem with its MMA solver.
pub fn bounded_trust_region(
  model : QuadraticModel,
  radius : Double,
  base : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> BoundedTrustRegionStep raise {
  if !radius.is_finite() || radius <= 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA trust radius")
  }
  let n = model.center.length()
  validate_quadratic(model, model.center)
  let (low, high) = bounded_step_limits(
    model.center,
    radius,
    base,
    lower,
    upper,
  )
  let result = @nlopt_mma.constrained_minimize(
    Array::make(n, 0.0),
    low,
    high,
    [0.0],
    current => {
      let objective = quadratic_model(model, current)
      let constraint = sphere_constraint(current, radius)
      {
        objective: objective.value,
        gradient: objective.gradient,
        constraints: [constraint.value],
        constraint_gradients: [constraint.gradient],
      }
    },
    max_evaluations=1000,
    xtol_absolute=Array::make(n, 1.0e-7 * radius),
  )
  let step = result.point
  let sphere = sphere_constraint(step, radius)
  let mut curvature = 0.0
  if sphere.value <= -1.0e-6 * radius * radius {
    let offset = [ for i in 0..<n => step[i] - model.center[i] ]
    let gradient = quadratic_model(model, offset).gradient
    let mut norm = 0.0
    for i in 0..<n {
      curvature += step[i] * (gradient[i] - model.gradient[i])
      norm += step[i] * step[i]
    }
    check_finite([curvature, norm])
    curvature = if norm <= 1.0e-16 * curvature {
      1.0e16
    } else {
      curvature / norm
    }
    check_finite([curvature])
  }
  {
    step,
    minimum_curvature: curvature,
    evaluations: result.evaluations,
    mma_stop: result.stop,
  }
}

///|
fn bounded_step_limits(
  center : ArrayView[Double],
  radius : Double,
  base : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> (Array[Double], Array[Double]) raise @common.OptimizeError {
  let n = center.length()
  if base.length() != n || lower.length() != n || upper.length() != n {
    raise @common.OptimizeError::InvalidInput(
      "invalid NEWUOA bounds dimensions",
    )
  }
  let low = Array::make(n, 0.0)
  let high = Array::make(n, 0.0)
  for j in 0..<n {
    if !base[j].is_finite() ||
      lower[j].is_nan() ||
      upper[j].is_nan() ||
      lower[j] > upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid NEWUOA bounds")
    }
    let relative_lower = lower[j] - base[j] - center[j]
    let relative_upper = upper[j] - base[j] - center[j]
    if (lower[j].is_finite() && !relative_lower.is_finite()) ||
      (upper[j].is_finite() && !relative_upper.is_finite()) {
      raise @common.OptimizeError::NumericalFailure("NEWUOA bound overflow")
    }
    low[j] = (-radius).max(relative_lower).min(0.0)
    high[j] = radius.min(relative_upper).max(0.0)
  }
  (low, high)
}
