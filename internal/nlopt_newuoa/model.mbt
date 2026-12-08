// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct ModelEvaluation {
  value : Double
  gradient : Array[Double]
}

///|
pub(all) struct QuadraticModel {
  points : Array[Array[Double]]
  center : Array[Double]
  gradient : Array[Double]
  hessian : Array[Double]
  implicit_hessian : Array[Double]
}

///|
fn check_finite(values : ArrayView[Double]) -> Unit raise @common.OptimizeError {
  if values.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "NEWUOA model arithmetic overflow",
    )
  }
}

///|
fn validate_points(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  step : ArrayView[Double],
  coefficients : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  let n = center.length()
  let npt = coefficients.length()
  if n == 0 ||
    npt == 0 ||
    points.length() != n ||
    step.length() != n ||
    center.any(value => !value.is_finite()) ||
    step.any(value => !value.is_finite()) ||
    coefficients.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA model dimensions")
  }
  for column in points {
    if column.length() != npt || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid NEWUOA model points")
    }
  }
}

///|
/// Evaluate NLopt NEWUOA's base-relative quadratic model and its gradient.
pub fn quadratic_model(
  model : QuadraticModel,
  step : ArrayView[Double],
) -> ModelEvaluation raise @common.OptimizeError {
  validate_quadratic(model, step)
  let n = model.center.length()
  let position = [ for i in 0..<n => model.center[i] + step[i] ]
  check_finite(position)
  let product = hessian_product(model, position)
  let gradient = Array::make(n, 0.0)
  let mut value = 0.0
  for i in 0..<n {
    value += (model.gradient[i] + 0.5 * product[i]) * position[i]
    gradient[i] = model.gradient[i] + product[i]
  }
  check_finite(gradient)
  check_finite([value])
  { value, gradient, }
}

///|
fn validate_quadratic(
  model : QuadraticModel,
  step : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  let n = model.center.length()
  validate_points(model.points, model.center, step, model.implicit_hessian)
  let wide_n = n.to_int64()
  if model.gradient.length() != n ||
    model.hessian.length().to_int64() != wide_n * (wide_n + 1L) / 2L ||
    model.gradient.any(value => !value.is_finite()) ||
    model.hessian.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA quadratic model")
  }
}

///|
fn hessian_product(
  model : QuadraticModel,
  position : ArrayView[Double],
) -> Array[Double] raise @common.OptimizeError {
  let n = model.center.length()
  let product = Array::make(n, 0.0)
  for k in 0..<model.implicit_hessian.length() {
    let mut dot = 0.0
    for j in 0..<n {
      dot += model.points[j][k] * position[j]
    }
    dot *= model.implicit_hessian[k]
    for i in 0..<n {
      product[i] += dot * model.points[i][k]
    }
  }
  let mut h = 0
  for j in 0..<n {
    for i in 0..<j {
      product[j] += model.hessian[h] * position[i]
      product[i] += model.hessian[h] * position[j]
      h += 1
    }
    product[j] += model.hessian[h] * position[j]
    h += 1
  }
  check_finite(product)
  product
}

///|
/// Evaluate the signed Lagrange model used in bounded NEWUOA geometry steps.
pub fn lagrange_model(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  coefficients : ArrayView[Double],
  linear : ArrayView[Double],
  step : ArrayView[Double],
  flip_sign : Bool,
) -> ModelEvaluation raise @common.OptimizeError {
  validate_points(points, center, step, coefficients)
  let n = center.length()
  if linear.length() != n || linear.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA Lagrange model")
  }
  let position = [ for i in 0..<n => center[i] + step[i] ]
  check_finite(position)
  let gradient = linear.to_owned()
  let mut value = 0.0
  for j in 0..<n {
    value += linear[j] * position[j]
  }
  for k in 0..<coefficients.length() {
    let mut dot = 0.0
    for j in 0..<n {
      dot += points[j][k] * position[j]
    }
    value += 0.5 * coefficients[k] * (dot * dot)
    dot *= coefficients[k]
    for j in 0..<n {
      gradient[j] += dot * points[j][k]
    }
  }
  if flip_sign {
    value = -value
    for j in 0..<n {
      gradient[j] = -gradient[j]
    }
  }
  check_finite(gradient)
  check_finite([value])
  { value, gradient, }
}

///|
/// Evaluate the trust-region inequality `||step||^2 - radius^2 <= 0`.
pub fn sphere_constraint(
  step : ArrayView[Double],
  radius : Double,
) -> ModelEvaluation raise @common.OptimizeError {
  if step.is_empty() ||
    step.any(value => !value.is_finite()) ||
    !radius.is_finite() ||
    radius <= 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA trust region")
  }
  let mut value = -radius * radius
  let gradient = Array::make(step.length(), 0.0)
  for i in 0..<step.length() {
    value += step[i] * step[i]
    gradient[i] = 2.0 * step[i]
  }
  check_finite(gradient)
  check_finite([value])
  { value, gradient, }
}
