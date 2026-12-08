// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c (trstlp).
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct TrustRegionStep {
  step : Array[Double]
  full : Bool
}

///|
priv enum TrustRegionPhase {
  StartStage
  Iterate
  AddConstraint
  AddDirection
  DeleteConstraint
  ObjectiveDirection
  TakeStep
  ObjectiveStage
  EndStage
}

///|
fn rotate_active_constraints(
  z : Array[Array[Double]],
  a : Array[Array[Double]],
  diagonal : Array[Double],
  active : Array[Int32],
  multipliers : Array[Double],
  n : Int32,
  count : Int32,
  index : Int32,
) -> Unit {
  if index >= count {
    return
  }
  let saved_index = active[index]
  let saved_multiplier = multipliers[index]
  for k in index..<count {
    let next = k + 1
    let constraint = active[next]
    let mut product = 0.0
    for i in 1..<=n {
      product += z[i][k] * a[constraint][i]
    }
    let length = (product * product + diagonal[next] * diagonal[next]).sqrt()
    let alpha = diagonal[next] / length
    let beta = product / length
    diagonal[next] = alpha * diagonal[k]
    diagonal[k] = length
    for i in 1..<=n {
      let value = alpha * z[i][next] + beta * z[i][k]
      z[i][next] = alpha * z[i][k] - beta * z[i][next]
      z[i][k] = value
    }
    active[k] = constraint
    multipliers[k] = multipliers[next]
  }
  active[count] = saved_index
  multipliers[count] = saved_multiplier
}

///|
/// Solve NLopt COBYLA's two-stage linearized trust-region subproblem.
/// Each constraint is `gradient[i] dot step >= rhs[i]`. The final gradient
/// is the negative objective gradient, as in NLopt's `trstlp`.
pub fn trust_region_step(
  gradients : ArrayView[Array[Double]],
  rhs : ArrayView[Double],
  objective_direction : ArrayView[Double],
  radius : Double,
) -> TrustRegionStep raise @common.OptimizeError {
  let n = objective_direction.length()
  let m = rhs.length()
  if n == 0 ||
    gradients.length() != m ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    objective_direction.any(value => !value.is_finite()) ||
    rhs.any(value => !value.is_finite()) ||
    gradients.any(row => {
      row.length() != n || row.any(value => !value.is_finite())
    }) {
    raise @common.OptimizeError::InvalidInput(
      "invalid COBYLA trust-region model",
    )
  }
  let a = [ for _ in 0..<(m + 2) => Array::make(n + 1, 0.0) ]
  let b = Array::make(m + 2, 0.0)
  for k in 1..<=m {
    b[k] = rhs[k - 1]
    for i in 1..<=n {
      a[k][i] = gradients[k - 1][i - 1]
    }
  }
  for i in 1..<=n {
    a[m + 1][i] = objective_direction[i - 1]
  }
  let z = [
    for i in 0..<=n => [ for j in 0..<=n => if i == j { 1.0 } else { 0.0 } ]
  ]
  let dx = Array::make(n + 1, 0.0)
  let active = Array::make(m + 2, 0)
  let diagonal = Array::make(n + 1, 0.0)
  let current = Array::make(m + 2, 0.0)
  let direction = Array::make(n + 1, 0.0)
  let trial = Array::make(n + 1, 0.0)
  let multipliers = Array::make(m + 2, 0.0)
  let mut count = 0
  let mut constraint_count = m
  let mut index = 0
  let mut maximum_residual = 0.0
  for k in 1..<=m {
    if b[k] > maximum_residual {
      maximum_residual = b[k]
      index = k
    }
  }
  for k in 1..<=m {
    active[k] = k
    current[k] = maximum_residual - b[k]
  }
  let mut phase = if maximum_residual == 0.0 {
    ObjectiveStage
  } else {
    StartStage
  }
  let mut best_value = 0.0
  let mut best_count = 0
  let mut remaining = 0
  let mut candidate = 0
  let mut full = true
  for ;; {
    match phase {
      StartStage => {
        best_value = 0.0
        remaining = 0
        phase = Iterate
      }
      Iterate => {
        let mut value = maximum_residual
        if constraint_count > m {
          value = 0.0
          for i in 1..<=n {
            value -= dx[i] * a[constraint_count][i]
          }
        }
        if remaining == 0 || value < best_value {
          best_value = value
          best_count = count
          remaining = 3
        } else if count > best_count {
          best_count = count
          remaining = 3
        } else {
          remaining -= 1
          if remaining == 0 {
            phase = EndStage
            continue
          }
        }
        phase = if index <= count { DeleteConstraint } else { AddConstraint }
      }
      AddConstraint => {
        candidate = active[index]
        for i in 1..<=n {
          trial[i] = a[candidate][i]
        }
        let mut total = 0.0
        for offset in 0..<(n - count) {
          let k = n - offset
          let mut product = 0.0
          let mut absolute = 0.0
          for i in 1..<=n {
            let value = z[i][k] * trial[i]
            product += value
            absolute += value.abs()
          }
          let low = absolute + product.abs() * 0.1
          let high = absolute + product.abs() * 0.2
          if absolute >= low || low >= high {
            product = 0.0
          }
          if total == 0.0 {
            total = product
          } else {
            let next = k + 1
            let length = (product * product + total * total).sqrt()
            let alpha = product / length
            let beta = total / length
            total = length
            for i in 1..<=n {
              let value = alpha * z[i][k] + beta * z[i][next]
              z[i][next] = alpha * z[i][next] - beta * z[i][k]
              z[i][k] = value
            }
          }
        }
        if total != 0.0 {
          count += 1
          diagonal[count] = total
          current[index] = current[count]
          current[count] = 0.0
          phase = AddDirection
          continue
        }
        let mut ratio = -1.0
        if count == 0 {
          phase = EndStage
          continue
        }
        for offset in 0..<count {
          let k = count - offset
          let mut product = 0.0
          let mut absolute = 0.0
          for i in 1..<=n {
            let value = z[i][k] * trial[i]
            product += value
            absolute += value.abs()
          }
          let low = absolute + product.abs() * 0.1
          let high = absolute + product.abs() * 0.2
          if absolute < low && low < high {
            let value = product / diagonal[k]
            if value > 0.0 && active[k] <= m {
              let candidate_ratio = current[k] / value
              if ratio < 0.0 || candidate_ratio < ratio {
                ratio = candidate_ratio
              }
            }
            if k >= 2 {
              let constraint = active[k]
              for i in 1..<=n {
                trial[i] -= value * a[constraint][i]
              }
            }
            multipliers[k] = value
          } else {
            multipliers[k] = 0.0
          }
        }
        if ratio < 0.0 {
          phase = EndStage
          continue
        }
        for k in 1..<=count {
          current[k] = (current[k] - ratio * multipliers[k]).max(0.0)
        }
        rotate_active_constraints(
          z, a, diagonal, active, current, n, count, index,
        )
        let mut value = 0.0
        for i in 1..<=n {
          value += z[i][count] * a[candidate][i]
        }
        if value == 0.0 {
          phase = EndStage
          continue
        }
        diagonal[count] = value
        current[index] = 0.0
        current[count] = ratio
        phase = AddDirection
      }
      AddDirection => {
        active[index] = active[count]
        active[count] = candidate
        if constraint_count > m && candidate != constraint_count {
          let k = count - 1
          let mut product = 0.0
          for i in 1..<=n {
            product += z[i][k] * a[candidate][i]
          }
          let length = (product * product + diagonal[count] * diagonal[count]).sqrt()
          let alpha = diagonal[count] / length
          let beta = product / length
          diagonal[count] = alpha * diagonal[k]
          diagonal[k] = length
          for i in 1..<=n {
            let value = alpha * z[i][count] + beta * z[i][k]
            z[i][count] = alpha * z[i][k] - beta * z[i][count]
            z[i][k] = value
          }
          active[count] = active[k]
          active[k] = candidate
          let saved = current[k]
          current[k] = current[count]
          current[count] = saved
        }
        if constraint_count > m {
          phase = ObjectiveDirection
          continue
        }
        let k = active[count]
        let mut value = 0.0
        for i in 1..<=n {
          value += direction[i] * a[k][i]
        }
        value = (value - 1.0) / diagonal[count]
        for i in 1..<=n {
          direction[i] -= value * z[i][count]
        }
        phase = TakeStep
      }
      DeleteConstraint => {
        rotate_active_constraints(
          z, a, diagonal, active, current, n, count, index,
        )
        count -= 1
        if constraint_count > m {
          phase = ObjectiveDirection
          continue
        }
        let mut value = 0.0
        for i in 1..<=n {
          value += direction[i] * z[i][count + 1]
        }
        for i in 1..<=n {
          direction[i] -= value * z[i][count + 1]
        }
        phase = TakeStep
      }
      ObjectiveDirection => {
        let value = 1.0 / diagonal[count]
        for i in 1..<=n {
          direction[i] = value * z[i][count]
        }
        phase = TakeStep
      }
      TakeStep => {
        let mut remaining_square = radius * radius
        let mut dot = 0.0
        let mut norm = 0.0
        for i in 1..<=n {
          if dx[i].abs() >= radius * 9.999999974752427e-7 {
            remaining_square -= dx[i] * dx[i]
          }
          dot += dx[i] * direction[i]
          norm += direction[i] * direction[i]
        }
        if remaining_square <= 0.0 {
          phase = EndStage
          continue
        }
        let mut length = (norm * remaining_square).sqrt()
        if dot.abs() >= length * 9.999999974752427e-7 {
          length = (norm * remaining_square + dot * dot).sqrt()
        }
        let full_step = remaining_square / (length + dot)
        let mut step = full_step
        if constraint_count == m {
          let low = step + maximum_residual * 0.1
          let high = step + maximum_residual * 0.2
          if step >= low || low >= high {
            phase = ObjectiveStage
            continue
          }
          step = step.min(maximum_residual)
        }
        if !step.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "COBYLA trust-region roundoff",
          )
        }
        for i in 1..<=n {
          trial[i] = dx[i] + step * direction[i]
        }
        let old_residual = maximum_residual
        if constraint_count == m {
          maximum_residual = 0.0
          for k in 1..<=count {
            let constraint = active[k]
            let mut value = b[constraint]
            for i in 1..<=n {
              value -= a[constraint][i] * trial[i]
            }
            maximum_residual = maximum_residual.max(value)
          }
        }
        for offset in 0..<count {
          let k = count - offset
          let mut product = 0.0
          let mut absolute = 0.0
          for i in 1..<=n {
            let value = z[i][k] * trial[i]
            product += value
            absolute += value.abs()
          }
          let low = absolute + product.abs() * 0.1
          let high = absolute + product.abs() * 0.2
          if absolute >= low || low >= high {
            product = 0.0
          }
          multipliers[k] = product / diagonal[k]
          if k >= 2 {
            let constraint = active[k]
            for i in 1..<=n {
              trial[i] -= multipliers[k] * a[constraint][i]
            }
          }
        }
        if constraint_count > m {
          multipliers[count] = multipliers[count].max(0.0)
        }
        for i in 1..<=n {
          trial[i] = dx[i] + step * direction[i]
        }
        for k in (count + 1)..<=constraint_count {
          let constraint = active[k]
          let mut sum = maximum_residual - b[constraint]
          let mut absolute = maximum_residual + b[constraint].abs()
          for i in 1..<=n {
            let value = a[constraint][i] * trial[i]
            sum += value
            absolute += value.abs()
          }
          let low = absolute + sum.abs() * 0.10000000149011612
          let high = absolute + sum.abs() * 0.20000000298023224
          if absolute >= low || low >= high {
            sum = 0.0
          }
          multipliers[k] = sum
        }
        let mut ratio = 1.0
        index = 0
        for k in 1..<=constraint_count {
          if multipliers[k] < 0.0 {
            let value = current[k] / (current[k] - multipliers[k])
            if value < ratio {
              ratio = value
              index = k
            }
          }
        }
        let fraction = 1.0 - ratio
        for i in 1..<=n {
          dx[i] = fraction * dx[i] + ratio * trial[i]
        }
        for k in 1..<=constraint_count {
          current[k] = (fraction * current[k] + ratio * multipliers[k]).max(0.0)
        }
        if constraint_count == m {
          maximum_residual = old_residual +
            ratio * (maximum_residual - old_residual)
        }
        if index > 0 {
          phase = Iterate
        } else if step == full_step {
          break
        } else {
          phase = ObjectiveStage
        }
      }
      ObjectiveStage => {
        constraint_count = m + 1
        index = constraint_count
        active[constraint_count] = constraint_count
        current[constraint_count] = 0.0
        phase = StartStage
      }
      EndStage =>
        if constraint_count == m {
          phase = ObjectiveStage
        } else {
          full = false
          break
        }
    }
  }
  if dx.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "COBYLA trust-region roundoff",
    )
  }
  { step: [ for i in 1..<=n => dx[i] ], full, }
}
