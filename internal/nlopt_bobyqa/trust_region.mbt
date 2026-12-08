// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct TrustRegionModel {
  points : Array[Array[Double]]
  point : Array[Double]
  gradient : Array[Double]
  hessian : Array[Double]
  implicit_hessian : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  radius : Double
}

///|
pub(all) struct TrustRegionStep {
  point : Array[Double]
  step : Array[Double]
  gradient : Array[Double]
  active : Array[Int32]
  squared_length : Double
  minimum_curvature : Double
}

///|
fn model_product(
  model : TrustRegionModel,
  direction : ArrayView[Double],
) -> Array[Double] raise @common.OptimizeError {
  let n = direction.length()
  let npt = model.implicit_hessian.length()
  let result = Array::make(n, 0.0)
  let mut ih = 0
  for j in 0..<n {
    result[j] = 0.0
    for i in 0..<=j {
      if i < j {
        result[j] += model.hessian[ih] * direction[i]
      }
      result[i] += model.hessian[ih] * direction[j]
      ih += 1
    }
  }
  for k in 0..<npt {
    if model.implicit_hessian[k] != 0.0 {
      let mut dot = 0.0
      for j in 0..<n {
        dot += model.points[j][k] * direction[j]
      }
      dot *= model.implicit_hessian[k]
      for i in 0..<n {
        result[i] += dot * model.points[i][k]
      }
    }
  }
  if result.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA Hessian product overflow",
    )
  }
  result
}

///|
fn validate_trust_region(
  model : TrustRegionModel,
) -> Unit raise @common.OptimizeError {
  let n = model.point.length()
  let npt = model.implicit_hessian.length()
  let wide_n = n.to_int64()
  if n == 0 ||
    npt == 0 ||
    model.gradient.length() != n ||
    model.lower.length() != n ||
    model.upper.length() != n ||
    model.points.length() != n ||
    model.hessian.length().to_int64() != wide_n * (wide_n + 1L) / 2L ||
    !model.radius.is_finite() ||
    model.radius <= 0.0 ||
    model.point.any(value => !value.is_finite()) ||
    model.gradient.any(value => !value.is_finite()) ||
    model.hessian.any(value => !value.is_finite()) ||
    model.implicit_hessian.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA trust region")
  }
  for j in 0..<n {
    if model.points[j].length() != npt ||
      model.points[j].any(value => !value.is_finite()) ||
      model.lower[j].is_nan() ||
      model.upper[j].is_nan() ||
      model.point[j] < model.lower[j] ||
      model.point[j] > model.upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA model bounds")
    }
  }
  let squared_radius = model.radius * model.radius
  if !squared_radius.is_finite() || squared_radius == 0.0 {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA trust-region radius overflow",
    )
  }
}

///|
priv struct TrustRegionState {
  step : Array[Double]
  gradient : Array[Double]
  active : Array[Int32]
  mut iterations : Int32
  mut active_count : Int32
  mut reduction : Double
  mut curvature : Double
}

///|
fn check_trust_values(
  values : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  if values.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA trust-region arithmetic overflow",
    )
  }
}

///|
fn boundary_refinement(
  model : TrustRegionModel,
  state : TrustRegionState,
) -> Unit raise @common.OptimizeError {
  let n = model.point.length()
  let d = state.step
  let g = state.gradient
  let active = state.active
  for ;; {
    if state.active_count >= n - 1 {
      return
    }
    let mut dredsq = 0.0
    let mut dredg = 0.0
    let mut gredsq = 0.0
    let reduced = Array::make(n, 0.0)
    for i in 0..<n {
      if active[i] == 0 {
        dredsq += d[i] * d[i]
        dredg += d[i] * g[i]
        gredsq += g[i] * g[i]
        reduced[i] = d[i]
      }
    }
    let hred = model_product(model, reduced)
    let mut restart = false
    for ;; {
      state.iterations += 1
      let determinant = gredsq * dredsq - dredg * dredg
      let threshold = state.reduction * 1.0e-4 * state.reduction
      check_trust_values([dredsq, dredg, gredsq, determinant, threshold])
      if determinant <= threshold {
        return
      }
      let norm = determinant.sqrt()
      let direction = Array::make(n, 0.0)
      for i in 0..<n {
        if active[i] == 0 {
          direction[i] = (dredg * d[i] - dredsq * g[i]) / norm
        }
      }
      check_trust_values(direction)
      let sredg = -norm
      let mut angbd = 1.0
      let mut iact = -1
      let mut bound_sign = 0
      for i in 0..<n {
        if active[i] != 0 {
          continue
        }
        let tempa = model.point[i] + d[i] - model.lower[i]
        let tempb = model.upper[i] - model.point[i] - d[i]
        if tempa <= 0.0 {
          state.active_count += 1
          active[i] = -1
          restart = true
          break
        }
        if tempb <= 0.0 {
          state.active_count += 1
          active[i] = 1
          restart = true
          break
        }
        let ssq = d[i] * d[i] + direction[i] * direction[i]
        check_trust_values([ssq])
        if (model.lower[i].is_finite() && !tempa.is_finite()) ||
          (model.upper[i].is_finite() && !tempb.is_finite()) {
          raise @common.OptimizeError::NumericalFailure(
            "BOBYQA trust-region bound overflow",
          )
        }
        let from_lower = model.point[i] - model.lower[i]
        let low_temp = ssq - from_lower * from_lower
        if low_temp > 0.0 {
          let temp = low_temp.sqrt() - direction[i]
          if angbd * temp > tempa {
            angbd = tempa / temp
            iact = i
            bound_sign = -1
          }
        }
        let from_upper = model.upper[i] - model.point[i]
        let high_temp = ssq - from_upper * from_upper
        if high_temp > 0.0 {
          let temp = high_temp.sqrt() + direction[i]
          if angbd * temp > tempb {
            angbd = tempb / temp
            iact = i
            bound_sign = 1
          }
        }
      }
      if restart {
        break
      }
      let hs = model_product(model, direction)
      let mut shs = 0.0
      let mut dhs = 0.0
      let mut dhd = 0.0
      for i in 0..<n {
        if active[i] == 0 {
          shs += direction[i] * hs[i]
          dhs += d[i] * hs[i]
          dhd += d[i] * hred[i]
        }
      }
      check_trust_values([angbd, shs, dhs, dhd])
      let intervals = (angbd * 17.0 + 3.1).to_int()
      let mut redmax = 0.0
      let mut selected = 0
      let mut redsav = 0.0
      let mut rdprev = 0.0
      let mut rdnext = 0.0
      for i in 1..<=intervals {
        let angle = angbd * i.to_double() / intervals.to_double()
        let sin = (angle + angle) / (1.0 + angle * angle)
        let temp = shs + angle * (angle * dhd - dhs - dhs)
        let reduction = sin * (angle * dredg - sredg - 0.5 * sin * temp)
        check_trust_values([reduction])
        if reduction > redmax {
          redmax = reduction
          selected = i
          rdprev = redsav
        } else if i == selected + 1 {
          rdnext = reduction
        }
        redsav = reduction
      }
      if selected == 0 {
        return
      }
      let mut angle = angbd * selected.to_double() / intervals.to_double()
      if selected < intervals {
        let temp = (rdnext - rdprev) / (redmax + redmax - rdprev - rdnext)
        angle = angbd *
          (selected.to_double() + 0.5 * temp) /
          intervals.to_double()
      }
      let cosine = (1.0 - angle * angle) / (1.0 + angle * angle)
      let sine = (angle + angle) / (1.0 + angle * angle)
      let temp = shs + angle * (angle * dhd - dhs - dhs)
      let decrease = sine * (angle * dredg - sredg - 0.5 * sine * temp)
      check_trust_values([angle, cosine, sine, decrease])
      if decrease <= 0.0 {
        return
      }
      dredg = 0.0
      gredsq = 0.0
      for i in 0..<n {
        g[i] += (cosine - 1.0) * hred[i] + sine * hs[i]
        if active[i] == 0 {
          d[i] = cosine * d[i] + sine * direction[i]
          dredg += d[i] * g[i]
          gredsq += g[i] * g[i]
        }
        hred[i] = cosine * hred[i] + sine * hs[i]
      }
      state.reduction += decrease
      check_trust_values([state.reduction, dredg, gredsq])
      if iact >= 0 && selected == intervals {
        state.active_count += 1
        active[iact] = bound_sign
        restart = true
        break
      }
      if decrease <= state.reduction * 0.01 {
        return
      }
    }
    if !restart {
      return
    }
  }
}

///|
/// Solve BOBYQA's bound-constrained quadratic trust-region subproblem.
pub fn trust_region_step(
  model : TrustRegionModel,
) -> TrustRegionStep raise @common.OptimizeError {
  validate_trust_region(model)
  let n = model.point.length()
  let state : TrustRegionState = {
    step: Array::make(n, 0.0),
    gradient: model.gradient.copy(),
    active: Array::make(n, 0),
    iterations: 0,
    active_count: 0,
    reduction: 0.0,
    curvature: -1.0,
  }
  for i in 0..<n {
    if model.point[i] <= model.lower[i] {
      if model.gradient[i] >= 0.0 {
        state.active[i] = -1
      }
    } else if model.point[i] >= model.upper[i] {
      if model.gradient[i] <= 0.0 {
        state.active[i] = 1
      }
    }
    if state.active[i] != 0 {
      state.active_count += 1
    }
  }
  let mut remaining_radius = model.radius * model.radius
  let direction = Array::make(n, 0.0)
  let mut boundary = false
  let mut done = false
  for ;; {
    let mut beta = 0.0
    let mut gredsq = 0.0
    let mut itermax = 0
    for ;; {
      let mut stepsq = 0.0
      for i in 0..<n {
        direction[i] = if state.active[i] != 0 {
          0.0
        } else if beta == 0.0 {
          -state.gradient[i]
        } else {
          beta * direction[i] - state.gradient[i]
        }
        stepsq += direction[i] * direction[i]
      }
      check_trust_values([stepsq, remaining_radius, state.reduction])
      if stepsq == 0.0 {
        done = true
        break
      }
      if beta == 0.0 {
        gredsq = stepsq
        itermax = state.iterations + n - state.active_count
      }
      let test_left = gredsq * remaining_radius
      let test_right = state.reduction * 1.0e-4 * state.reduction
      check_trust_values([test_left, test_right])
      if test_left <= test_right {
        done = true
        break
      }
      let hs = model_product(model, direction)
      let mut residual = remaining_radius
      let mut ds = 0.0
      let mut shs = 0.0
      for i in 0..<n {
        if state.active[i] == 0 {
          residual -= state.step[i] * state.step[i]
          ds += direction[i] * state.step[i]
          shs += direction[i] * hs[i]
        }
      }
      check_trust_values([residual, ds, shs])
      if residual <= 0.0 {
        boundary = true
        break
      }
      let root_argument = stepsq * residual + ds * ds
      check_trust_values([root_argument])
      let root = root_argument.sqrt()
      let blen = if ds < 0.0 {
        (root - ds) / stepsq
      } else {
        residual / (root + ds)
      }
      let mut length = blen
      if shs > 0.0 {
        length = length.min(gredsq / shs)
      }
      let mut iact = -1
      for i in 0..<n {
        if direction[i] != 0.0 {
          let current = model.point[i] + state.step[i]
          let distance = if direction[i] > 0.0 {
            (model.upper[i] - current) / direction[i]
          } else {
            (model.lower[i] - current) / direction[i]
          }
          if distance < length {
            length = distance
            iact = i
          }
        }
      }
      check_trust_values([blen, length])
      let mut decrease = 0.0
      let previous_gredsq = gredsq
      if length > 0.0 {
        state.iterations += 1
        let curvature = shs / stepsq
        if iact < 0 && curvature > 0.0 {
          state.curvature = if state.curvature == -1.0 {
            curvature
          } else {
            state.curvature.min(curvature)
          }
        }
        gredsq = 0.0
        for i in 0..<n {
          state.gradient[i] += length * hs[i]
          if state.active[i] == 0 {
            gredsq += state.gradient[i] * state.gradient[i]
          }
          state.step[i] += length * direction[i]
        }
        decrease = (length * (previous_gredsq - 0.5 * length * shs)).max(0.0)
        state.reduction += decrease
        check_trust_values(state.step)
        check_trust_values(state.gradient)
        check_trust_values([gredsq, decrease, state.reduction])
      }
      if iact >= 0 {
        state.active_count += 1
        state.active[iact] = if direction[iact] < 0.0 { -1 } else { 1 }
        remaining_radius -= state.step[iact] * state.step[iact]
        if remaining_radius <= 0.0 {
          boundary = true
        }
        break
      }
      if length < blen {
        if state.iterations == itermax || decrease <= state.reduction * 0.01 {
          done = true
          break
        }
        beta = gredsq / previous_gredsq
        check_trust_values([beta])
      } else {
        boundary = true
        break
      }
    }
    if done || boundary {
      break
    }
  }
  if boundary {
    state.curvature = 0.0
    boundary_refinement(model, state)
  }
  let point = Array::make(n, 0.0)
  let mut squared_length = 0.0
  for i in 0..<n {
    point[i] = (model.point[i] + state.step[i])
      .min(model.upper[i])
      .max(model.lower[i])
    if state.active[i] == -1 {
      point[i] = model.lower[i]
    } else if state.active[i] == 1 {
      point[i] = model.upper[i]
    }
    state.step[i] = point[i] - model.point[i]
    squared_length += state.step[i] * state.step[i]
  }
  check_trust_values(point)
  check_trust_values(state.step)
  check_trust_values(state.gradient)
  check_trust_values([squared_length, state.curvature])
  {
    point,
    step: state.step,
    gradient: state.gradient,
    active: state.active,
    squared_length,
    minimum_curvature: state.curvature,
  }
}
