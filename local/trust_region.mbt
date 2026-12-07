///|
/// Solution of a dense trust-region quadratic model.
#derive(Debug)
pub(all) struct TrustRegionStep {
  step : Array[Double]
  value : Double
  multiplier : Double
}

///|
fn spectral_coordinates(
  values : ArrayView[Double],
  projected : ArrayView[Double],
  lambda : Double,
) -> Array[Double]? {
  let coordinates = Array::make(values.length(), 0.0)
  for i in 0..<values.length() {
    let denominator = values[i] + lambda
    if denominator == 0.0 {
      if projected[i] != 0.0 {
        return None
      }
    } else {
      coordinates[i] = -projected[i] / denominator
      if !coordinates[i].is_finite() {
        return None
      }
    }
  }
  Some(coordinates)
}

///|
/// Globally minimize `g'd + d'Bd/2` subject to `||d|| <= radius`, using a
/// dense symmetric eigensolve. Indefinite models and the hard case where the
/// gradient is orthogonal to the minimum eigenspace are supported. The input
/// Hessian must be finite and symmetric; no callback or budget is involved.
///
/// ```mbt check
/// test {
///   let result = @local.trust_region_subproblem(
///     [2.0, 0.0],
///     [[1.0, 0.0], [0.0, 1.0]],
///     1.0,
///   )
///   assert_true((result.step[0] + 1.0).abs() < 1.0e-8)
/// }
/// ```
pub fn trust_region_subproblem(
  gradient : ArrayView[Double],
  hessian : ArrayView[Array[Double]],
  radius : Double,
) -> TrustRegionStep raise OptimizeError {
  let n = gradient.length()
  if n == 0 ||
    gradient.any(v => !v.is_finite()) ||
    hessian.length() != n ||
    hessian.any(row => row.length() != n || row.any(v => !v.is_finite())) ||
    !radius.is_finite() ||
    radius <= 0.0 {
    raise OptimizeError::InvalidInput("invalid trust-region subproblem")
  }
  let (values, vectors) = @linalg.symmetric_eigen(hessian) catch {
    @linalg.LinearAlgebraError::InvalidInput(_) =>
      raise OptimizeError::InvalidInput(
        "trust-region Hessian must be symmetric",
      )
    error =>
      raise OptimizeError::NumericalFailure(
        "trust-region eigensolve failed: \{Repr(error)}",
      )
  }
  let projected = [
    for j in 0..<n => {
      let mut sum = 0.0
      for i in 0..<n {
        sum += vectors[i][j] * gradient[i]
      }
      sum
    }
  ]
  let gradient_size = gradient_norm(gradient)
  if !gradient_size.is_finite() || projected.any(v => !v.is_finite()) {
    raise OptimizeError::NumericalFailure("trust-region gradient overflow")
  }
  let mut minimum = 0
  for i in 0..<n {
    if values[i] < values[minimum] {
      minimum = i
    }
  }
  let lower = (-values[minimum]).max(0.0)
  let at_lower = spectral_coordinates(values[:], projected[:], lower)
  let mut multiplier = lower
  let coordinates = match at_lower {
    Some(z) if gradient_norm(z[:]) <= radius => {
      if lower > 0.0 {
        let relative = gradient_norm(z[:]) / radius
        z[minimum] += radius *
          ((1.0 - relative) * (1.0 + relative)).max(0.0).sqrt()
      }
      z
    }
    _ => {
      let increment = (gradient_size / radius).max(1.0)
      let mut hi = lower + increment
      if !hi.is_finite() || hi <= lower {
        raise OptimizeError::NumericalFailure(
          "trust-region multiplier overflow",
        )
      }
      for ;; {
        let trial = spectral_coordinates(values[:], projected[:], hi)
        if trial is Some(z) && gradient_norm(z[:]) <= radius {
          break
        }
        let next = lower + 2.0 * (hi - lower)
        if !next.is_finite() || next <= hi {
          raise OptimizeError::NumericalFailure(
            "trust-region multiplier overflow",
          )
        }
        hi = next
      }
      let mut lo = lower
      for _ in 0..<120 {
        let mid = lo + 0.5 * (hi - lo)
        let trial = spectral_coordinates(values[:], projected[:], mid)
        if trial is Some(z) && gradient_norm(z[:]) <= radius {
          hi = mid
        } else {
          lo = mid
        }
      }
      multiplier = hi
      match spectral_coordinates(values[:], projected[:], hi) {
        Some(z) => {
          if gradient_norm(z[:]) < radius * (1.0 - 1.0e-8) {
            let resolution = 2.220446049250313e-16 * lower.abs()
            if lower <= 0.0 || hi - lower > 2.0 * resolution {
              raise OptimizeError::NumericalFailure(
                "trust-region secular equation did not converge",
              )
            }
            let other = z.mapi((i, value) => {
              if values[i] == values[minimum] {
                0.0
              } else {
                value
              }
            })
            let projected_minimum = projected.mapi((i, value) => {
              if values[i] == values[minimum] {
                value
              } else {
                0.0
              }
            })
            let other_norm = gradient_norm(other[:])
            if other_norm > radius {
              raise OptimizeError::NumericalFailure(
                "trust-region near-hard case is outside the radius",
              )
            }
            let relative = other_norm / radius
            let remaining = radius *
              ((1.0 - relative) * (1.0 + relative)).max(0.0).sqrt()
            let projected_norm = gradient_norm(projected_minimum[:])
            for i in 0..<z.length() {
              if values[i] == values[minimum] {
                z[i] = if projected_norm == 0.0 {
                  if i == minimum {
                    remaining
                  } else {
                    0.0
                  }
                } else {
                  -remaining * (projected_minimum[i] / projected_norm)
                }
              }
            }
          }
          z
        }
        None =>
          raise OptimizeError::NumericalFailure(
            "trust-region secular solve failed",
          )
      }
    }
  }
  let step = [
    for i in 0..<n => {
      let mut sum = 0.0
      for j in 0..<n {
        sum += vectors[i][j] * coordinates[j]
      }
      sum
    }
  ]
  let mut value = dot(gradient, step[:])
  for i in 0..<n {
    for j in 0..<n {
      value += 0.5 * step[i] * hessian[i][j] * step[j]
    }
  }
  if step.any(v => !v.is_finite()) || !value.is_finite() {
    raise OptimizeError::NumericalFailure("trust-region model overflow")
  }
  { step, value, multiplier, }
}
