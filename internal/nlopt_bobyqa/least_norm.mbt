// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct LeastNormUpdate {
  model : QuadraticModel
  rejected_count : Int32
  gradient_norm_squared : Double
  interpolant_norm_squared : Double
  replaced : Bool
}

///|
/// Apply BOBYQA's three-consecutive-test safeguard to the quadratic model.
pub fn least_norm_update(
  model : QuadraticModel,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  rejected_count : Int32,
) -> LeastNormUpdate raise @common.OptimizeError {
  let state = model.interpolation
  validate_lagrange(state)
  let n = state.point.length()
  let npt = state.points[0].length()
  let wide_n = n.to_int64()
  if lower.length() != n ||
    upper.length() != n ||
    model.values.length() != npt ||
    model.gradient.length() != n ||
    model.hessian.length().to_int64() != wide_n * (wide_n + 1L) / 2L ||
    model.implicit_hessian.length() != npt ||
    model.values.any(x => !x.is_finite()) ||
    model.gradient.any(x => !x.is_finite()) ||
    model.hessian.any(x => !x.is_finite()) ||
    model.implicit_hessian.any(x => !x.is_finite()) ||
    rejected_count < 0 ||
    rejected_count > 2 {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA least-norm model")
  }
  for i in 0..<n {
    if lower[i].is_nan() ||
      upper[i].is_nan() ||
      state.point[i] < lower[i] ||
      state.point[i] > upper[i] {
      raise @common.OptimizeError::InvalidInput(
        "invalid BOBYQA least-norm bounds",
      )
    }
  }
  let value_diff = [
    for k in 0..<npt => model.values[k] - model.values[state.best]
  ]
  let coefficients = Array::make(npt, 0.0)
  for column in state.zmat {
    let mut sum = 0.0
    for k in 0..<npt {
      sum += column[k] * value_diff[k]
    }
    for k in 0..<npt {
      coefficients[k] += sum * column[k]
    }
  }
  let work = Array::make(npt, 0.0)
  for k in 0..<npt {
    let mut sum = 0.0
    for j in 0..<n {
      sum += state.points[j][k] * state.point[j]
    }
    work[k] = sum * coefficients[k]
  }
  let gradient = Array::make(n, 0.0)
  let mut gradient_sq = 0.0
  let mut interpolant_sq = 0.0
  for i in 0..<n {
    let mut sum = 0.0
    for k in 0..<npt {
      sum = sum +
        state.bmat[i][k] * value_diff[k] +
        state.points[i][k] * work[k]
    }
    gradient[i] = sum
    let mut model_component = model.gradient[i]
    let mut interpolant_component = sum
    if state.point[i] == lower[i] {
      model_component = model_component.min(0.0)
      interpolant_component = interpolant_component.min(0.0)
    } else if state.point[i] == upper[i] {
      model_component = model_component.max(0.0)
      interpolant_component = interpolant_component.max(0.0)
    }
    gradient_sq += model_component * model_component
    interpolant_sq += interpolant_component * interpolant_component
  }
  check_lagrange_values(value_diff)
  check_lagrange_values(coefficients)
  check_lagrange_values(work)
  check_lagrange_values(gradient)
  check_lagrange_values([gradient_sq, interpolant_sq, 10.0 * interpolant_sq])
  let next_count = if gradient_sq < 10.0 * interpolant_sq {
    0
  } else {
    rejected_count + 1
  }
  if next_count >= 3 {
    let result : QuadraticModel = {
      ..model,
      gradient,
      hessian: Array::make(model.hessian.length(), 0.0),
      implicit_hessian: coefficients,
    }
    {
      model: result,
      rejected_count: 0,
      gradient_norm_squared: gradient_sq,
      interpolant_norm_squared: interpolant_sq,
      replaced: true,
    }
  } else {
    {
      model,
      rejected_count: next_count,
      gradient_norm_squared: gradient_sq,
      interpolant_norm_squared: interpolant_sq,
      replaced: false,
    }
  }
}
