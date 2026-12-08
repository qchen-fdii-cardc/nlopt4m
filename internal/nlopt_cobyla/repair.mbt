// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct SimplexRepair {
  vertex : Int32
  displacement : Array[Double]
}

///|
/// Choose and randomize an NLopt COBYLA simplex geometry repair step.
pub fn Simplex::repair_step(
  self : Simplex,
  model : LinearModel,
  geometry : SimplexGeometry,
  radius : Double,
  penalty : Double,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed : Ref[UInt32],
) -> SimplexRepair raise @common.OptimizeError {
  let n = self.pole.length()
  if self.evaluations != n + 1 ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    !penalty.is_finite() ||
    penalty < 0.0 ||
    geometry.acceptable ||
    geometry.sigma.length() != n ||
    geometry.eta.length() != n ||
    geometry.sigma.any(value => !value.is_finite() || value <= 0.0) ||
    geometry.eta.any(value => !value.is_finite() || value < 0.0) ||
    lower.length() != n ||
    upper.length() != n ||
    model.objective_direction.length() != n ||
    model.gradients.length() + 2 != self.samples[n].length() ||
    model.gradients.any(row => {
      row.length() != n || row.any(value => !value.is_finite())
    }) ||
    model.objective_direction.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA simplex repair")
  }
  for i in 0..<n {
    if lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
      raise @common.OptimizeError::InvalidInput("invalid COBYLA repair bounds")
    }
  }
  let mut drop = -1
  let mut threshold = 2.1 * radius
  for j in 0..<n {
    if geometry.eta[j] > threshold {
      drop = j
      threshold = geometry.eta[j]
    }
  }
  if drop < 0 {
    for j in 0..<n {
      if geometry.sigma[j] < threshold {
        drop = j
        threshold = geometry.sigma[j]
      }
    }
  }
  if drop < 0 {
    raise @common.OptimizeError::NumericalFailure("no COBYLA repair vertex")
  }
  let factor = 0.5 * radius * geometry.sigma[drop]
  let step = [ for i in 0..<n => factor * self.inverse[drop][i] ]
  let mut positive_violation = 0.0
  let mut negative_violation = 0.0
  for k in 0..<model.gradients.length() {
    let mut sum = 0.0
    for i in 0..<n {
      sum += model.gradients[k][i] * step[i]
    }
    let value = self.samples[n][k]
    positive_violation = positive_violation.max(-sum - value)
    negative_violation = negative_violation.max(sum - value)
  }
  let mut objective_sum = 0.0
  for i in 0..<n {
    objective_sum += model.objective_direction[i] * step[i]
  }
  if !positive_violation.is_finite() ||
    !negative_violation.is_finite() ||
    !objective_sum.is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "COBYLA repair model overflow",
    )
  }
  let weighted_change = penalty * (positive_violation - negative_violation)
  let doubled_objective = objective_sum + objective_sum
  if !weighted_change.is_finite() || !doubled_objective.is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "COBYLA repair merit overflow",
    )
  }
  let sign = if weighted_change > doubled_objective { -1.0 } else { 1.0 }
  for i in 0..<n {
    step[i] = sign * step[i] * simplex_random(seed, 0.01, 1.0)
    for ;; {
      if self.pole[i] + step[i] > upper[i] {
        step[i] = -step[i]
      }
      if self.pole[i] + step[i] < lower[i] {
        if self.pole[i] - step[i] <= upper[i] {
          step[i] = -step[i]
        } else {
          let previous = step[i]
          step[i] *= 0.5
          if step[i] == previous {
            raise @common.OptimizeError::NumericalFailure(
              "COBYLA repair step cannot reach bounds",
            )
          }
          continue
        }
      }
      break
    }
    if !step[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "COBYLA repair step overflow",
      )
    }
  }
  { vertex: drop, displacement: step, }
}
