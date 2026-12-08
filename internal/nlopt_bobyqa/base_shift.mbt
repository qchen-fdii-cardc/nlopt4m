// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct ShiftedModel {
  model : QuadraticModel
  base : Array[Double]
  trial : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
}

///|
/// Shift BOBYQA's model origin to its current best interpolation point.
pub fn shift_model_base(
  model : QuadraticModel,
  base : ArrayView[Double],
  trial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> ShiftedModel raise @common.OptimizeError {
  let state = model.interpolation
  validate_lagrange(state)
  let n = state.point.length()
  let npt = state.points[0].length()
  let wide_n = n.to_int64()
  if base.length() != n ||
    trial.length() != n ||
    lower.length() != n ||
    upper.length() != n ||
    model.values.length() != npt ||
    model.gradient.length() != n ||
    model.hessian.length().to_int64() != wide_n * (wide_n + 1L) / 2L ||
    model.implicit_hessian.length() != npt ||
    base.any(x => !x.is_finite()) ||
    trial.any(x => !x.is_finite()) ||
    model.values.any(x => !x.is_finite()) ||
    model.gradient.any(x => !x.is_finite()) ||
    model.hessian.any(x => !x.is_finite()) ||
    model.implicit_hessian.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA base shift")
  }
  for i in 0..<n {
    if lower[i].is_nan() ||
      upper[i].is_nan() ||
      state.point[i] < lower[i] ||
      state.point[i] > upper[i] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA shift bounds")
    }
  }
  let points = [ for column in state.points => column.copy() ]
  let bmat = [ for column in state.bmat => column.copy() ]
  let hessian = model.hessian.copy()
  let mut point_sq = 0.0
  for i in 0..<n {
    point_sq += state.point[i] * state.point[i]
  }
  check_lagrange_values([point_sq])
  let fraction = 0.25 * point_sq
  let mut sum_implicit = 0.0
  let projection = Array::make(npt, 0.0)
  let work = Array::make(n, 0.0)
  let vlag = Array::make(npt.max(n), 0.0)
  for k in 0..<npt {
    sum_implicit += model.implicit_hessian[k]
    let mut sum = -0.5 * point_sq
    for i in 0..<n {
      sum += points[i][k] * state.point[i]
    }
    projection[k] = sum
    let temp = fraction - 0.5 * sum
    for i in 0..<n {
      work[i] = bmat[i][k]
      vlag[i] = sum * points[i][k] + temp * state.point[i]
      for j in 0..<=i {
        bmat[j][npt + i] += work[i] * vlag[j] + vlag[i] * work[j]
      }
    }
  }
  for column in state.zmat {
    let mut sumz = 0.0
    let mut sumw = 0.0
    for k in 0..<npt {
      sumz += column[k]
      vlag[k] = projection[k] * column[k]
      sumw += vlag[k]
    }
    for j in 0..<n {
      let mut sum = (fraction * sumz - 0.5 * sumw) * state.point[j]
      for k in 0..<npt {
        sum += vlag[k] * points[j][k]
      }
      work[j] = sum
      for k in 0..<npt {
        bmat[j][k] += sum * column[k]
      }
    }
    for i in 0..<n {
      let temp = work[i]
      for j in 0..<=i {
        bmat[j][npt + i] += temp * work[j]
      }
    }
  }
  let mut ih = 0
  for j in 0..<n {
    work[j] = -0.5 * sum_implicit * state.point[j]
    for k in 0..<npt {
      work[j] += model.implicit_hessian[k] * points[j][k]
      points[j][k] -= state.point[j]
    }
    for i in 0..<=j {
      hessian[ih] += work[i] * state.point[j] + state.point[i] * work[j]
      bmat[j][npt + i] = bmat[i][npt + j]
      ih += 1
    }
  }
  let shifted_base = Array::make(n, 0.0)
  let shifted_trial = Array::make(n, 0.0)
  let shifted_lower = Array::make(n, 0.0)
  let shifted_upper = Array::make(n, 0.0)
  for i in 0..<n {
    shifted_base[i] = base[i] + state.point[i]
    shifted_trial[i] = trial[i] - state.point[i]
    shifted_lower[i] = lower[i] - state.point[i]
    shifted_upper[i] = upper[i] - state.point[i]
    if (lower[i].is_finite() && !shifted_lower[i].is_finite()) ||
      (upper[i].is_finite() && !shifted_upper[i].is_finite()) {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA shifted bound overflow",
      )
    }
  }
  for column in points {
    check_lagrange_values(column)
  }
  for column in bmat {
    check_lagrange_values(column)
  }
  check_lagrange_values(hessian)
  check_lagrange_values(shifted_base)
  check_lagrange_values(shifted_trial)
  {
    model: {
      ..model,
      interpolation: { ..state, points, point: Array::make(n, 0.0), bmat, },
      hessian,
    },
    base: shifted_base,
    trial: shifted_trial,
    lower: shifted_lower,
    upper: shifted_upper,
  }
}
