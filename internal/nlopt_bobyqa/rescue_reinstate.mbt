// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
fn rescue_coordinate(
  identifier : RescuePoint,
  first : ArrayView[Double],
  second : ArrayView[Double],
  axis : Int32,
) -> Double {
  match identifier {
    First(i) => if i == axis { first[i] } else { 0.0 }
    Second(i) => if i == axis { second[i] } else { 0.0 }
    Cross(i, j) =>
      if i == axis {
        first[i]
      } else if j == axis {
        first[j]
      } else {
        0.0
      }
    Center | Original => 0.0
  }
}

///|
/// Reinstate well-conditioned original interpolation points during rescue.
pub fn rescue_reinstate(
  initial : RescueSetup,
) -> RescueSetup raise @common.OptimizeError {
  let state = initial.model.interpolation
  validate_lagrange(state)
  let n = state.point.length()
  let npt = state.points[0].length()
  if initial.identifiers.length() != npt ||
    initial.distances.length() != npt ||
    initial.first_steps.length() != n ||
    initial.second_steps.length() != n ||
    initial.first_steps.any(value => !value.is_finite() || value == 0.0) ||
    initial.second_steps.any(value => !value.is_finite() || value == 0.0) ||
    state.point.any(value => value != 0.0) ||
    !(initial.identifiers[state.best] is Original) ||
    initial.distances[state.best] != 0.0 ||
    initial.distances.any(value => !value.is_finite() || value < 0.0) ||
    !initial.distance_increment.is_finite() ||
    initial.distance_increment < 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA rescue selection state",
    )
  }
  for k in 0..<npt {
    let valid = match initial.identifiers[k] {
      Original => k == state.best
      First(i) | Second(i) => i >= 0 && i < n
      Cross(i, j) => i >= 0 && i < n && j >= 0 && j < n && i != j
      Center => false
    }
    if !valid {
      raise @common.OptimizeError::InvalidInput(
        "invalid BOBYQA rescue point identifier",
      )
    }
  }
  let identifiers = initial.identifiers.copy()
  let distances = initial.distances.copy()
  let mut bmat = [ for column in state.bmat => column.copy() ]
  let mut zmat = [ for column in state.zmat => column.copy() ]
  let mut remaining = npt - 1
  for ;; {
    let mut smallest = 0.0
    let mut knew = -1
    for k in 0..<npt {
      if distances[k] > 0.0 && (smallest == 0.0 || distances[k] < smallest) {
        smallest = distances[k]
        knew = k
      }
    }
    if knew < 0 {
      break
    }
    let direction = [ for j in 0..<n => state.points[j][knew] ]
    let work = Array::make(npt, 0.0)
    for k in 0..<npt {
      let mut sum = 0.0
      if k != state.best {
        for j in 0..<n {
          let coordinate = match identifiers[k] {
            Original => state.points[j][k]
            identifier =>
              rescue_coordinate(
                identifier,
                initial.first_steps,
                initial.second_steps,
                j,
              )
          }
          sum += direction[j] * coordinate
        }
      }
      work[k] = 0.5 * sum * sum
    }
    let weights = Array::make(npt + n, 0.0)
    for k in 0..<npt {
      for j in 0..<n {
        weights[k] += bmat[j][k] * direction[j]
      }
    }
    let mut beta = 0.0
    for column in zmat {
      let mut sum = 0.0
      for k in 0..<npt {
        sum += column[k] * work[k]
      }
      beta -= sum * sum
      for k in 0..<npt {
        weights[k] += sum * column[k]
      }
    }
    let mut bsum = 0.0
    let mut dsq = 0.0
    for j in 0..<n {
      let mut sum = 0.0
      for k in 0..<npt {
        sum += bmat[j][k] * work[k]
      }
      bsum += sum * direction[j]
      for i in 0..<n {
        sum += bmat[j][npt + i] * direction[i]
      }
      bsum += sum * direction[j]
      weights[npt + j] = sum
      dsq += direction[j] * direction[j]
    }
    beta = 0.5 * dsq * dsq + beta - bsum
    weights[state.best] += 1.0
    check_lagrange_values(work)
    check_lagrange_values(weights)
    check_lagrange_values([beta, dsq])
    let mut denominator = 0.0
    let mut maximum_weight = 0.0
    let mut kold = -1
    for k in 0..<npt {
      if !(identifiers[k] is Original) {
        let mut diagonal = 0.0
        for column in zmat {
          diagonal += column[k] * column[k]
        }
        let den = beta * diagonal + weights[k] * weights[k]
        check_lagrange_values([diagonal, den])
        if den > denominator {
          denominator = den
          kold = k
        }
      }
      maximum_weight = maximum_weight.max(weights[k] * weights[k])
    }
    check_lagrange_values([denominator, maximum_weight])
    if denominator <= 0.01 * maximum_weight {
      distances[knew] = -distances[knew] - initial.distance_increment
      check_lagrange_values([distances[knew]])
      continue
    }
    if kold < 0 {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA rescue provisional point missing",
      )
    }
    for column in bmat {
      let value = column[kold]
      column[kold] = column[knew]
      column[knew] = value
    }
    for column in zmat {
      let value = column[kold]
      column[kold] = column[knew]
      column[knew] = value
    }
    identifiers[kold] = identifiers[knew]
    identifiers[knew] = Original
    distances[knew] = 0.0
    remaining -= 1
    let weight = weights[kold]
    weights[kold] = weights[knew]
    weights[knew] = weight
    let updated = interpolation_update(
      bmat, zmat, weights, beta, denominator, knew,
    )
    bmat = updated.bmat
    zmat = updated.zmat
    if remaining == 0 {
      break
    }
    for k in 0..<npt {
      distances[k] = distances[k].abs()
    }
  }
  {
    ..initial,
    model: { ..initial.model, interpolation: { ..state, bmat, zmat, }, },
    identifiers,
    distances,
  }
}
