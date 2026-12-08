// Adapted from NLopt 2.11.0 src/algs/mma/ccsa_quadratic.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
/// Evaluate the non-preconditioned NLopt CCSAQ dual model.
pub fn quadratic_dual_evaluate(
  model : DualModel,
  multipliers : ArrayView[Double],
) -> DualEvaluation raise @common.OptimizeError {
  validate_dual_model(model, multipliers)
  if model.constraints.any(value => value.is_nan()) {
    raise @common.OptimizeError::InvalidInput(
      "CCSAQ dual constraints must be finite",
    )
  }
  let n = model.point.length()
  let m = model.constraints.length()
  let point = model.point.copy()
  let constraint_models = model.constraints.copy()
  let mut value = model.objective
  let mut objective_model = model.objective
  let mut model_weight = 0.0
  for i in 0..<m {
    value += multipliers[i] * constraint_models[i]
  }
  for j in 0..<n {
    let sigma = model.sigma[j]
    if sigma == 0.0 {
      continue
    }
    let mut u = model.rho
    let mut v = model.objective_gradient[j]
    for i in 0..<m {
      u += model.constraint_rho[i] * multipliers[i]
      v += model.constraint_gradients[i][j] * multipliers[i]
    }
    let sigma2 = sigma * sigma
    let mut dx = -sigma2 * v / u
    if dx.abs() > sigma {
      dx = if dx < 0.0 { -sigma } else { sigma }
    }
    let current = (model.point[j] + dx).min(model.upper[j]).max(model.lower[j])
    point[j] = current
    dx = current - model.point[j]
    let dx2 = dx * dx
    value += v * dx + 0.5 * u * dx2 / sigma2
    let weight = 0.5 * dx2 / sigma2
    objective_model += model.objective_gradient[j] * dx + model.rho * weight
    model_weight += weight
    for i in 0..<m {
      constraint_models[i] += model.constraint_gradients[i][j] * dx +
        model.constraint_rho[i] * weight
    }
  }
  if !value.is_finite() ||
    !objective_model.is_finite() ||
    !model_weight.is_finite() ||
    point.any(coordinate => !coordinate.is_finite()) ||
    constraint_models.any(constraint => !constraint.is_finite()) {
    raise @common.OptimizeError::NumericalFailure("CCSAQ dual model overflow")
  }
  {
    value: -value,
    gradient: [
      for constraint in constraint_models => -constraint
    ],
    point,
    objective_model,
    model_weight,
    constraint_models,
  }
}
