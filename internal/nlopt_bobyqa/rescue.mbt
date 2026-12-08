// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum RescueStop {
  StopValue
  EvaluationLimit
}

///|
pub(all) struct RescueResult {
  model : QuadraticModel
  base : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  evaluations : Int32
  stop : RescueStop?
}

///|
fn rescue_hessian_index(i : Int32, j : Int32) -> Int32 {
  let high = i.max(j).to_int64()
  let low = i.min(j).to_int64()
  (high * (high + 1L) / 2L + low).to_int()
}

///|
fn rescue_result(
  setup : RescueSetup,
  best : Int32,
  evaluations : Int32,
  stop : RescueStop?,
) -> RescueResult {
  let state = setup.model.interpolation
  let point = [ for column in state.points => column[best] ]
  {
    model: { ..setup.model, interpolation: { ..state, best, point, }, },
    base: setup.base,
    lower: setup.lower,
    upper: setup.upper,
    evaluations,
    stop,
  }
}

///|
/// Rebuild an ill-conditioned interpolation model. The returned gradient is at
/// the shifted base, even if a newly sampled point becomes the best point.
pub fn rescue_model(
  model : QuadraticModel,
  base : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  sl : ArrayView[Double],
  su : ArrayView[Double],
  radius : Double,
  evaluate : (ArrayView[Double]) -> Double raise,
  evaluations : Int32,
  max_evaluations : Int32,
  target : Double?,
) -> RescueResult raise {
  if evaluations < 0 ||
    max_evaluations <= 0 ||
    evaluations > max_evaluations ||
    lower.length() != base.length() ||
    upper.length() != base.length() ||
    (target is Some(value) && !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA rescue limits")
  }
  for i in 0..<base.length() {
    if lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA rescue bounds")
    }
  }
  let setup = rescue_reinstate(rescue_setup(model, base, sl, su, radius))
  let state = setup.model.interpolation
  let n = state.point.length()
  let npt = state.points[0].length()
  let mut best = state.best
  let mut count = evaluations
  let fbase = setup.model.values[best]
  for kpt in 0..<npt {
    let identifier = setup.identifiers[kpt]
    if identifier is Original {
      continue
    }
    if count >= max_evaluations {
      return rescue_result(setup, best, count, Some(EvaluationLimit))
    }
    let previous = [ for column in state.points => column[kpt] ]
    let coefficient = setup.model.implicit_hessian[kpt]
    for j in 0..<n {
      state.points[j][kpt] = 0.0
      let factor = coefficient * previous[j]
      for i in 0..<=j {
        setup.model.hessian[rescue_hessian_index(i, j)] += factor * previous[i]
      }
    }
    setup.model.implicit_hessian[kpt] = 0.0
    let (p, q) = match identifier {
      First(i) => (Some(i), None)
      Second(i) => (None, Some(i))
      Cross(i, j) => (Some(i), Some(j))
      Original | Center =>
        raise @common.OptimizeError::NumericalFailure(
          "invalid BOBYQA provisional rescue point",
        )
    }
    let mut xp = 0.0
    let mut xq = 0.0
    if p is Some(i) {
      xp = setup.first_steps[i]
      state.points[i][kpt] = xp
    }
    if q is Some(i) {
      xq = if p is None { setup.second_steps[i] } else { setup.first_steps[i] }
      state.points[i][kpt] = xq
    }
    let mut prediction = fbase
    if p is Some(i) {
      prediction += xp *
        (
          setup.model.gradient[i] +
          0.5 * xp * setup.model.hessian[rescue_hessian_index(i, i)]
        )
    }
    if q is Some(j) {
      prediction += xq *
        (
          setup.model.gradient[j] +
          0.5 * xq * setup.model.hessian[rescue_hessian_index(j, j)]
        )
      if p is Some(i) {
        prediction += xp * xq * setup.model.hessian[rescue_hessian_index(i, j)]
      }
    }
    for k in 0..<npt {
      let mut product = 0.0
      if p is Some(i) {
        product += xp * state.points[i][k]
      }
      if q is Some(j) {
        product += xq * state.points[j][k]
      }
      prediction += 0.5 * setup.model.implicit_hessian[k] * product * product
    }
    check_lagrange_values([prediction])
    let displacement = [ for column in state.points => column[kpt] ]
    let point = solver_point(
      setup.base,
      displacement,
      lower,
      upper,
      setup.lower,
      setup.upper,
    )
    let value = evaluate(point)
    if !value.is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "invalid BOBYQA objective value",
      )
    }
    count += 1
    setup.model.values[kpt] = value
    if value < setup.model.values[best] {
      best = kpt
    }
    if target is Some(target_value) && value < target_value {
      return rescue_result(setup, best, count, Some(StopValue))
    }
    if count >= max_evaluations {
      return rescue_result(setup, best, count, Some(EvaluationLimit))
    }
    let difference = value - prediction
    check_lagrange_values([difference])
    for i in 0..<n {
      setup.model.gradient[i] += difference * state.bmat[i][kpt]
    }
    for k in 0..<npt {
      let mut sum = 0.0
      for column in state.zmat {
        sum += column[k] * column[kpt]
      }
      let factor = difference * sum
      match setup.identifiers[k] {
        Original => setup.model.implicit_hessian[k] += factor
        First(i) => {
          let x = setup.first_steps[i]
          setup.model.hessian[rescue_hessian_index(i, i)] += factor * (x * x)
        }
        Second(i) => {
          let x = setup.second_steps[i]
          setup.model.hessian[rescue_hessian_index(i, i)] += factor * (x * x)
        }
        Cross(i, j) => {
          let x = setup.first_steps[i]
          let y = setup.first_steps[j]
          setup.model.hessian[rescue_hessian_index(i, i)] += factor * (x * x)
          setup.model.hessian[rescue_hessian_index(j, j)] += factor * (y * y)
          setup.model.hessian[rescue_hessian_index(i, j)] += factor * x * y
        }
        Center =>
          raise @common.OptimizeError::NumericalFailure(
            "invalid BOBYQA rescue center identifier",
          )
      }
    }
    check_lagrange_values(setup.model.gradient)
    check_lagrange_values(setup.model.hessian)
    check_lagrange_values(setup.model.implicit_hessian)
    setup.identifiers[kpt] = Original
  }
  rescue_result(setup, best, count, None)
}
