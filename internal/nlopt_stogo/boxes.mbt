// Adapted from NLopt 2.11.0 src/algs/stogo/global.cc and tools.cc.
// Copyright (c) 1998 S. Zertchaninov and K. Madsen.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug)
pub(all) struct Trial {
  x : Array[Double]
  value : Double
}

///|
#derive(Debug)
pub(all) struct Box {
  lower : Array[Double]
  upper : Array[Double]
  trials : Array[Trial]
}

///|
fn validate_box(box : Box) -> Unit raise @common.OptimizeError {
  let n = box.lower.length()
  if n == 0 || box.upper.length() != n {
    raise @common.OptimizeError::InvalidInput("invalid StoGO box dimension")
  }
  for i in 0..<n {
    if !box.lower[i].is_finite() ||
      !box.upper[i].is_finite() ||
      box.lower[i] > box.upper[i] ||
      !(box.upper[i] - box.lower[i]).is_finite() {
      raise @common.OptimizeError::InvalidInput("invalid StoGO box bounds")
    }
  }
  for trial in box.trials {
    if trial.x.length() != n || !trial.value.is_finite() {
      raise @common.OptimizeError::InvalidInput("invalid StoGO trial")
    }
    for i in 0..<n {
      if !trial.x[i].is_finite() ||
        trial.x[i] < box.lower[i] ||
        trial.x[i] > box.upper[i] {
        raise @common.OptimizeError::InvalidInput("StoGO trial outside box")
      }
    }
  }
}

///|
/// Deterministic trial starts in the order consumed by the upstream search.
pub fn regular_samples(
  box : Box,
  count : Int32,
) -> Array[Array[Double]] raise @common.OptimizeError {
  validate_box(box)
  let n = box.lower.length()
  if count < 0 || count.to_int64() > 2L * n.to_int64() + 1L {
    raise @common.OptimizeError::InvalidInput("invalid StoGO sample count")
  }
  if count == 0 {
    return []
  }
  let middle = [
    for i in 0..<n => (box.upper[i] - box.lower[i]).abs() / 2.0 + box.lower[i]
  ]
  let added : Array[Array[Double]] = []
  for i in 0..<(count - 1) {
    let axis = i / 2
    let sign = if i % 2 == 0 { 1.0 } else { -1.0 }
    let x = middle.copy()
    x[axis] = middle[axis] + sign * 0.3 * (box.upper[axis] - box.lower[axis])
    added.push(x)
  }
  added.push(middle)
  [
    for i in 0..<added.length() => added[added.length() - 1 - i]
  ]
}

///|
/// Random trial starts in the order consumed after the regular starts.
pub fn random_samples(
  box : Box,
  count : Int32,
  random : @rng.NloptMt19937,
) -> Array[Array[Double]] raise @common.OptimizeError {
  validate_box(box)
  if count < 0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid StoGO random sample count",
    )
  }
  let added = [
    for _ in 0..<count => {
      [
        for i in 0..<box.lower.length() => {
          random.uniform(lower=box.lower[i], upper=box.upper[i])
        }
      ]
    }
  ]
  [
    for i in 0..<added.length() => added[added.length() - 1 - i]
  ]
}

///|
/// Split by the longest side or, with multiple trials, greatest dispersion.
pub fn split(box : Box) -> (Box, Box) raise @common.OptimizeError {
  validate_box(box)
  let n = box.lower.length()
  let mut axis = 0
  let mut width = box.upper[0] - box.lower[0]
  for i in 1..<n {
    let candidate = box.upper[i] - box.lower[i]
    if candidate > width {
      width = candidate
      axis = i
    }
  }
  let mut cut = box.lower[axis] + width / 2.0
  if box.trials.length() > 1 {
    let mean = Array::make(n, 0.0)
    for trial in box.trials {
      for i in 0..<n {
        mean[i] += trial.x[i]
      }
    }
    let scale = 1.0 / box.trials.length().to_double()
    for i in 0..<n {
      mean[i] *= scale
    }
    let dispersion = Array::make(n, 0.0)
    for trial in box.trials {
      for i in 0..<n {
        let diff = mean[i] - trial.x[i]
        dispersion[i] += diff * diff
      }
    }
    axis = 0
    for i in 1..<n {
      if dispersion[i] * scale > dispersion[axis] * scale {
        axis = i
      }
    }
    cut = mean[axis]
  }
  if !cut.is_finite() {
    raise @common.OptimizeError::NumericalFailure("StoGO split overflow")
  }
  let left : Box = {
    lower: box.lower.copy(),
    upper: box.upper.copy(),
    trials: [],
  }
  let right : Box = {
    lower: box.lower.copy(),
    upper: box.upper.copy(),
    trials: [],
  }
  left.upper[axis] = cut
  right.lower[axis] = cut
  for trial in box.trials {
    if trial.x[axis] <= cut {
      left.trials.push(trial)
    } else {
      right.trials.push(trial)
    }
  }
  (left, right)
}

///|
/// Upstream pairwise estimate for pruning candidate boxes.
pub fn lower_bound(
  box : Box,
  max_gradient : Double,
) -> Double raise @common.OptimizeError {
  validate_box(box)
  if !max_gradient.is_finite() || max_gradient < 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid StoGO gradient bound")
  }
  let mut bound = 1.7976931348623157e308
  for trial in box.trials {
    bound = bound.min(trial.value)
  }
  for i in 0..<box.trials.length() {
    for j in (i + 1)..<box.trials.length() {
      let a = box.trials[i]
      let b = box.trials[j]
      let mut sum = 0.0
      for k in 0..<box.lower.length() {
        let difference = a.x[k] - b.x[k]
        sum += difference * difference
      }
      let estimate = 0.5 * (a.value + b.value - max_gradient * sum.sqrt())
      if !estimate.is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "StoGO lower bound overflow",
        )
      }
      bound = bound.min(estimate)
    }
  }
  bound
}
