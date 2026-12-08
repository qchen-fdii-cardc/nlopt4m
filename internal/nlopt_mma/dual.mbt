// Adapted from NLopt 2.11.0 src/algs/mma/mma.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct DualModel {
  point : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  sigma : Array[Double]
  objective : Double
  objective_gradient : Array[Double]
  rho : Double
  constraints : Array[Double]
  constraint_gradients : Array[Array[Double]]
  constraint_rho : Array[Double]
}

///|
pub(all) struct DualEvaluation {
  value : Double
  gradient : Array[Double]
  point : Array[Double]
  objective_model : Double
  model_weight : Double
  constraint_models : Array[Double]
}

///|
fn validate_dual_model(
  model : DualModel,
  multipliers : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  let n = model.point.length()
  let m = model.constraints.length()
  if n == 0 ||
    model.lower.length() != n ||
    model.upper.length() != n ||
    model.sigma.length() != n ||
    model.objective_gradient.length() != n ||
    model.constraint_gradients.length() != m ||
    model.constraint_rho.length() != m ||
    multipliers.length() != m ||
    !model.objective.is_finite() ||
    !model.rho.is_finite() ||
    model.rho <= 0.0 ||
    model.point.any(value => !value.is_finite()) ||
    model.objective_gradient.any(value => !value.is_finite()) ||
    model.sigma.any(value => !value.is_finite() || value < 0.0) ||
    model.constraint_rho.any(value => !value.is_finite() || value <= 0.0) ||
    multipliers.any(value => !value.is_finite() || value < 0.0) {
    raise @common.OptimizeError::InvalidInput("invalid MMA dual model")
  }
  for j in 0..<n {
    if model.lower[j].is_nan() ||
      model.upper[j].is_nan() ||
      model.lower[j] > model.point[j] ||
      model.point[j] > model.upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid MMA dual bounds")
    }
  }
  for i in 0..<m {
    if model.constraint_gradients[i].length() != n ||
      (!model.constraints[i].is_finite() && !model.constraints[i].is_nan()) ||
      (
        !model.constraints[i].is_nan() &&
        model.constraint_gradients[i].any(value => !value.is_finite())
      ) {
      raise @common.OptimizeError::InvalidInput("invalid MMA dual constraint")
    }
  }
}

///|
/// Evaluate NLopt MMA's minimized dual and its analytic gradient. Constraint
/// values use NLopt's `c(x) <= 0` convention. As in NLopt, a NaN constraint
/// value disables that constraint in this model.
pub fn dual_evaluate(
  model : DualModel,
  multipliers : ArrayView[Double],
) -> DualEvaluation raise @common.OptimizeError {
  validate_dual_model(model, multipliers)
  let n = model.point.length()
  let m = model.constraints.length()
  let point = model.point.copy()
  let constraint_models = [
    for value in model.constraints => if value.is_nan() { 0.0 } else { value }
  ]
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
    let mut u = model.objective_gradient[j]
    let mut v = model.objective_gradient[j].abs() * sigma + 0.5 * model.rho
    for i in 0..<m {
      if !model.constraints[i].is_nan() {
        let gradient = model.constraint_gradients[i][j]
        u += gradient * multipliers[i]
        v += (gradient.abs() * sigma + 0.5 * model.constraint_rho[i]) *
          multipliers[i]
      }
    }
    let sigma2 = sigma * sigma
    u *= sigma2
    let ratio = u / (v * sigma)
    let offset = u / v / (-1.0 - (1.0 - ratio * ratio).abs().sqrt())
    let mut current = model.point[j] + offset
    if current > model.upper[j] {
      current = model.upper[j]
    } else if current < model.lower[j] {
      current = model.lower[j]
    }
    if current > model.point[j] + 0.9 * sigma {
      current = model.point[j] + 0.9 * sigma
    } else if current < model.point[j] - 0.9 * sigma {
      current = model.point[j] - 0.9 * sigma
    }
    point[j] = current
    let dx = current - model.point[j]
    let dx2 = dx * dx
    let inverse = 1.0 / (sigma2 - dx2)
    value += (u * dx + v * dx2) * inverse
    let c = sigma2 * dx
    objective_model += (
        model.objective_gradient[j] * c +
        (model.objective_gradient[j].abs() * sigma + 0.5 * model.rho) * dx2
      ) *
      inverse
    model_weight += 0.5 * dx2 * inverse
    for i in 0..<m {
      if !model.constraints[i].is_nan() {
        let gradient = model.constraint_gradients[i][j]
        constraint_models[i] += (
            gradient * c +
            (gradient.abs() * sigma + 0.5 * model.constraint_rho[i]) * dx2
          ) *
          inverse
      }
    }
  }
  if !value.is_finite() ||
    !objective_model.is_finite() ||
    !model_weight.is_finite() ||
    point.any(coordinate => !coordinate.is_finite()) ||
    constraint_models.any(constraint => !constraint.is_finite()) {
    raise @common.OptimizeError::NumericalFailure("MMA dual model overflow")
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
