// Adapted from NLopt 2.11.0 src/algs/stogo/local.cc.
// Copyright (c) 1998 S. Zertchaninov and K. Madsen.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum LocalStatus {
  New
  Old
  Outside
  EvaluationLimit
  IterationLimit
}

///|
#derive(Debug)
pub(all) struct LocalResult {
  trial : Trial
  status : LocalStatus
  evaluations : Int32
  max_gradient : Double
}

///|
fn inside(box : Box, x : ArrayView[Double]) -> Bool {
  for i in 0..<x.length() {
    if x[i] < box.lower[i] || x[i] > box.upper[i] {
      return false
    }
  }
  true
}

///|
fn close_to_trial(box : Box, x : ArrayView[Double]) -> Trial? {
  for trial in box.trials {
    let difference = x.mapi((i, value) => value - trial.x[i])
    if norm(difference) <= 0.1 {
      return Some(trial)
    }
  }
  None
}

///|
fn checked_evaluation(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  x : ArrayView[Double],
) -> (Double, Array[Double]) raise {
  let (value, gradient) = objective(x)
  if !value.is_finite() ||
    gradient.length() != x.length() ||
    gradient.any(v => !v.is_finite()) {
    raise @common.OptimizeError::InvalidEvaluation("invalid StoGO evaluation")
  }
  (value, gradient.copy())
}

///|
/// Original StoGO local search, with a remaining objective-evaluation budget.
pub fn local_search(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  box : Box,
  domain : Box,
  start : Trial,
  max_gradient : Double,
  remaining_evaluations~ : Int32,
) -> LocalResult raise {
  validate_box(box)
  validate_box(domain)
  let n = box.lower.length()
  if domain.lower.length() != n ||
    n.to_int64() * 50L > 2147483647L ||
    start.x.length() != n ||
    start.x.any(v => !v.is_finite()) ||
    !inside(box, start.x) ||
    !inside(domain, start.x) ||
    !max_gradient.is_finite() ||
    max_gradient < 0.0 ||
    remaining_evaluations <= 0 {
    raise @common.OptimizeError::InvalidInput("invalid StoGO local search")
  }
  for i in 0..<n {
    if box.lower[i] < domain.lower[i] || box.upper[i] > domain.upper[i] {
      raise @common.OptimizeError::InvalidInput("StoGO box outside domain")
    }
  }
  if close_to_trial(box, start.x) is Some(trial) {
    return {
      trial: { x: start.x.copy(), value: trial.value, },
      status: Old,
      evaluations: 0,
      max_gradient,
    }
  }
  let mut x = start.x.copy()
  let (initial_value, initial_gradient) = checked_evaluation(objective, x)
  let mut evaluations = 1
  if evaluations >= remaining_evaluations {
    return { trial: start, status: EvaluationLimit, evaluations, max_gradient, }
  }
  let mut f = initial_value
  let mut gradient = initial_gradient
  let b = [
    for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
  ]
  let h = [
    for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
  ]
  let mut closest = 1.7976931348623157e308
  let mut shortest = box.upper[0] - box.lower[0]
  for i in 0..<n {
    closest = closest.min((x[i] - box.lower[i]).min(box.upper[i] - x[i]))
    shortest = shortest.min(box.upper[i] - box.lower[i])
  }
  let mut delta = closest * 0.5
  if delta < 2.220446049250313e-16 {
    delta = 1.0 / 7.0 * shortest
  }
  let mut outside = 0
  let mut maxgrad = max_gradient
  let mut status : LocalStatus = IterationLimit
  for _ in 0..<(50 * n) {
    let mut inf_norm = 2.2250738585072014e-308
    for value in gradient {
      inf_norm = inf_norm.max(value.abs())
    }
    maxgrad = maxgrad.max(inf_norm)
    let gradient_norm = norm(gradient)
    if !gradient_norm.is_finite() || !delta.is_finite() {
      raise @common.OptimizeError::NumericalFailure("StoGO local overflow")
    }
    if gradient_norm < 1.0e-4 {
      status = New
      break
    }
    let step = dogleg(gradient, b, h, delta)
    let step_norm = norm(step)
    if !step_norm.is_finite() || step.any(v => !v.is_finite()) {
      raise @common.OptimizeError::NumericalFailure("StoGO step overflow")
    }
    let mut next = x.mapi((i, value) => step[i] + value)
    if next.any(v => !v.is_finite()) {
      raise @common.OptimizeError::NumericalFailure("StoGO point overflow")
    }
    if !inside(domain, next) {
      status = Outside
      break
    } else if !inside(box, next) {
      outside += 1
      if outside > 1 {
        status = Outside
        break
      }
    } else {
      outside = 0
    }
    let (evaluated, next_gradient) = checked_evaluation(objective, next)
    evaluations += 1
    if evaluations >= remaining_evaluations {
      return {
        trial: start,
        status: EvaluationLimit,
        evaluations,
        max_gradient,
      }
    }
    let half_b_step = matrix_vector(b, step, 0.5)
    let ratio = (evaluated - f) / (dot(gradient, step) + dot(step, half_b_step))
    if ratio.is_nan() {
      raise @common.OptimizeError::NumericalFailure("invalid StoGO model ratio")
    }
    if ratio > 0.75 {
      delta *= 2.0
    }
    if ratio < 0.25 {
      delta /= 3.0
    }
    if ratio > 0.0 {
      let y = next_gradient.mapi((i, value) => -gradient[i] + value)
      let alpha = dot(y, step)
      if alpha > 1.4901161193847656e-8 * step_norm * norm(y) {
        let z = matrix_vector(b, step, 1.0)
        let beta = -1.0 / dot(step, z)
        rank_update(b, 1.0 / alpha, y, y)
        rank_update(b, beta, z, z)
        let hz = matrix_vector(h, y, 1.0)
        let hy = matrix_vector(h, y, 1.0, transpose=true)
        let coefficient = (1.0 + dot(y, hz) / alpha) / alpha
        rank_update(h, coefficient, step, step)
        rank_update(h, -1.0 / alpha, hz, step)
        rank_update(h, -1.0 / alpha, step, hy)
      }
      let mut done = step_norm < norm(x) * 1.0e-4
      let mut next_value = evaluated
      if close_to_trial(box, next) is Some(trial) {
        next = trial.x.copy()
        next_value = trial.value
        status = Old
        done = true
      }
      x = next
      gradient = next_gradient
      f = next_value
      if done {
        if status != Old {
          status = New
        }
        break
      }
    }
  }
  if !inside(box, x) {
    status = Outside
    f = 1.7976931348623157e308
  }
  if outside > 0 {
    status = Outside
  }
  { trial: { x, value: f, }, status, evaluations, max_gradient: maxgrad, }
}
