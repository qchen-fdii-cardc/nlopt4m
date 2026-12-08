// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct AlternativeModel {
  points : Array[Array[Double]]
  point : Array[Double]
  bmat : Array[Array[Double]]
  zmat : Array[Array[Double]]
  lower : Array[Double]
  upper : Array[Double]
  best : Int32
  replacement : Int32
  radius : Double
}

///|
pub(all) struct AlternativeMove {
  point : Array[Double]
  cauchy_point : Array[Double]?
  alpha : Double
  cauchy : Double
}

///|
fn check_alternative_values(
  values : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  if values.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA alternative-move arithmetic overflow",
    )
  }
}

///|
fn validate_alternative(
  model : AlternativeModel,
) -> Unit raise @common.OptimizeError {
  let n = model.point.length()
  let npt = if model.points.length() == 0 {
    0
  } else {
    model.points[0].length()
  }
  if n == 0 ||
    model.points.length() != n ||
    model.bmat.length() != n ||
    model.lower.length() != n ||
    model.upper.length() != n ||
    npt <= n + 1 ||
    model.zmat.length() != npt - n - 1 ||
    model.best < 0 ||
    model.best >= npt ||
    model.replacement < 0 ||
    model.replacement >= npt ||
    model.best == model.replacement ||
    !model.radius.is_finite() ||
    model.radius <= 0.0 ||
    model.point.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA alternative move")
  }
  for i in 0..<n {
    if model.points[i].length() != npt ||
      model.points[i].any(x => !x.is_finite()) ||
      model.bmat[i].length() != npt + n ||
      model.bmat[i].any(x => !x.is_finite()) ||
      model.lower[i].is_nan() ||
      model.upper[i].is_nan() ||
      model.point[i] < model.lower[i] ||
      model.point[i] > model.upper[i] ||
      model.point[i] != model.points[i][model.best] {
      raise @common.OptimizeError::InvalidInput(
        "invalid BOBYQA alternative-move model",
      )
    }
  }
  for column in model.zmat {
    if column.length() != npt || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA ZMAT")
    }
  }
  let squared_radius = model.radius * model.radius
  if !squared_radius.is_finite() ||
    squared_radius == 0.0 ||
    !(model.radius + model.radius).is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA alternative-move radius overflow",
    )
  }
}

///|
fn alternative_cauchy(
  model : AlternativeModel,
  hcol : ArrayView[Double],
  gradient : Array[Double],
) -> (Array[Double]?, Double) raise @common.OptimizeError {
  let n = model.point.length()
  let npt = hcol.length()
  let bigstep = model.radius + model.radius
  let mut saved_point : Array[Double]? = None
  let mut saved_cauchy = 0.0
  for iteration in 0..<2 {
    let w = Array::make(n, 0.0)
    let mut fixed_sq = 0.0
    let mut free_sq = 0.0
    for i in 0..<n {
      let a = (model.point[i] - model.lower[i]).min(gradient[i])
      let b = (model.point[i] - model.upper[i]).max(gradient[i])
      if a > 0.0 || b < 0.0 {
        w[i] = bigstep
        free_sq += gradient[i] * gradient[i]
      }
    }
    check_alternative_values([free_sq])
    if free_sq == 0.0 {
      return (None, 0.0)
    }
    let mut step = 0.0
    for ;; {
      let remaining = model.radius * model.radius - fixed_sq
      if remaining <= 0.0 {
        break
      }
      let previous_fixed_sq = fixed_sq
      step = (remaining / free_sq).sqrt()
      free_sq = 0.0
      for i in 0..<n {
        if w[i] == bigstep {
          let trial = model.point[i] - step * gradient[i]
          if trial <= model.lower[i] {
            w[i] = model.lower[i] - model.point[i]
            fixed_sq += w[i] * w[i]
          } else if trial >= model.upper[i] {
            w[i] = model.upper[i] - model.point[i]
            fixed_sq += w[i] * w[i]
          } else {
            free_sq += gradient[i] * gradient[i]
          }
        }
      }
      check_alternative_values([step, fixed_sq, free_sq])
      if fixed_sq <= previous_fixed_sq || free_sq == 0.0 {
        break
      }
    }
    let candidate = Array::make(n, 0.0)
    let mut gw = 0.0
    for i in 0..<n {
      if w[i] == bigstep {
        w[i] = -step * gradient[i]
        candidate[i] = (model.point[i] + w[i])
          .min(model.upper[i])
          .max(model.lower[i])
      } else if w[i] == 0.0 {
        candidate[i] = model.point[i]
      } else if gradient[i] > 0.0 {
        candidate[i] = model.lower[i]
      } else {
        candidate[i] = model.upper[i]
      }
      gw += gradient[i] * w[i]
    }
    let mut curvature = 0.0
    for k in 0..<npt {
      let mut dot = 0.0
      for i in 0..<n {
        dot += model.points[i][k] * w[i]
      }
      curvature += hcol[k] * dot * dot
    }
    if iteration == 1 {
      curvature = -curvature
    }
    check_alternative_values(w)
    check_alternative_values(candidate)
    check_alternative_values([gw, curvature])
    let mut cauchy = 0.0
    if curvature > -gw && curvature < -(1.0 + 2.0.sqrt()) * gw {
      let scale = -gw / curvature
      for i in 0..<n {
        candidate[i] = (model.point[i] + scale * w[i])
          .min(model.upper[i])
          .max(model.lower[i])
      }
      let value = 0.5 * gw * scale
      cauchy = value * value
    } else {
      let value = gw + 0.5 * curvature
      cauchy = value * value
    }
    check_alternative_values(candidate)
    check_alternative_values([cauchy])
    if iteration == 0 {
      saved_point = Some(candidate)
      saved_cauchy = cauchy
      for i in 0..<n {
        gradient[i] = -gradient[i]
      }
    } else if cauchy >= saved_cauchy {
      return (if cauchy > 0.0 { Some(candidate) } else { None }, cauchy)
    }
  }
  (if saved_cauchy > 0.0 { saved_point } else { None }, saved_cauchy)
}

///|
/// Choose BOBYQA's line-search and constrained-Cauchy geometry moves.
/// The Cauchy point is absent when its predicted value is zero.
pub fn alternative_move(
  model : AlternativeModel,
) -> AlternativeMove raise @common.OptimizeError {
  validate_alternative(model)
  let n = model.point.length()
  let npt = model.points[0].length()
  let hcol = Array::make(npt, 0.0)
  for column in model.zmat {
    let factor = column[model.replacement]
    for k in 0..<npt {
      hcol[k] += factor * column[k]
    }
  }
  let alpha = hcol[model.replacement]
  let gradient = [ for i in 0..<n => model.bmat[i][model.replacement] ]
  for k in 0..<npt {
    let mut dot = 0.0
    for i in 0..<n {
      dot += model.points[i][k] * model.point[i]
    }
    dot *= hcol[k]
    for i in 0..<n {
      gradient[i] += dot * model.points[i][k]
    }
  }
  check_alternative_values(hcol)
  check_alternative_values(gradient)
  let mut best_prediction = 0.0
  let mut best_index = -1
  let mut best_step = 0.0
  let mut best_bound = 0
  for k in 0..<npt {
    if k == model.best {
      continue
    }
    let mut derivative = 0.0
    let mut distance_sq = 0.0
    for i in 0..<n {
      let difference = model.points[i][k] - model.point[i]
      derivative += gradient[i] * difference
      distance_sq += difference * difference
    }
    check_alternative_values([derivative, distance_sq])
    if distance_sq == 0.0 {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA duplicate interpolation point",
      )
    }
    let mut upper_step = model.radius / distance_sq.sqrt()
    let mut lower_step = -upper_step
    let minimum_upper = 1.0.min(upper_step)
    let mut lower_bound = 0
    let mut upper_bound = 0
    for i in 0..<n {
      let difference = model.points[i][k] - model.point[i]
      if difference > 0.0 {
        if lower_step * difference < model.lower[i] - model.point[i] {
          lower_step = (model.lower[i] - model.point[i]) / difference
          lower_bound = -i - 1
        }
        if upper_step * difference > model.upper[i] - model.point[i] {
          upper_step = minimum_upper.max(
            (model.upper[i] - model.point[i]) / difference,
          )
          upper_bound = i + 1
        }
      } else if difference < 0.0 {
        if lower_step * difference > model.upper[i] - model.point[i] {
          lower_step = (model.upper[i] - model.point[i]) / difference
          lower_bound = i + 1
        }
        if upper_step * difference < model.lower[i] - model.point[i] {
          upper_step = minimum_upper.max(
            (model.lower[i] - model.point[i]) / difference,
          )
          upper_bound = -i - 1
        }
      }
    }
    check_alternative_values([lower_step, upper_step])
    let mut step = lower_step
    let mut bound = lower_bound
    let mut vlag = 0.0
    if k == model.replacement {
      let diff = derivative - 1.0
      vlag = lower_step * (derivative - lower_step * diff)
      let upper_value = upper_step * (derivative - upper_step * diff)
      if upper_value.abs() > vlag.abs() {
        step = upper_step
        vlag = upper_value
        bound = upper_bound
      }
      let half_derivative = 0.5 * derivative
      if (half_derivative - diff * lower_step) *
        (half_derivative - diff * upper_step) <
        0.0 {
        let value = half_derivative * half_derivative / diff
        if value.abs() > vlag.abs() {
          step = half_derivative / diff
          vlag = value
          bound = 0
        }
      }
    } else {
      vlag = lower_step * (1.0 - lower_step)
      let upper_value = upper_step * (1.0 - upper_step)
      if upper_value.abs() > vlag.abs() {
        step = upper_step
        vlag = upper_value
        bound = upper_bound
      }
      if upper_step > 0.5 && vlag.abs() < 0.25 {
        step = 0.5
        vlag = 0.25
        bound = 0
      }
      vlag *= derivative
    }
    let temp = step * (1.0 - step) * distance_sq
    let prediction = vlag * vlag * (vlag * vlag + 0.5 * alpha * temp * temp)
    check_alternative_values([step, vlag, prediction])
    if prediction > best_prediction {
      best_prediction = prediction
      best_index = k
      best_step = step
      best_bound = bound
    }
  }
  if best_index < 0 {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA alternative move has no usable direction",
    )
  }
  let point = Array::make(n, 0.0)
  for i in 0..<n {
    point[i] = (model.point[i] +
      best_step * (model.points[i][best_index] - model.point[i]))
      .min(model.upper[i])
      .max(model.lower[i])
  }
  if best_bound < 0 {
    point[-best_bound - 1] = model.lower[-best_bound - 1]
  } else if best_bound > 0 {
    point[best_bound - 1] = model.upper[best_bound - 1]
  }
  check_alternative_values(point)
  let (cauchy_point, cauchy) = alternative_cauchy(model, hcol[:], gradient)
  { point, cauchy_point, alpha, cauchy, }
}
