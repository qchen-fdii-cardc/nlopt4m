// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum PreliminaryStop {
  Initialized
  StopValue
  EvaluationLimit
}

///|
pub(all) struct PreliminaryModel {
  base : Array[Double]
  points : Array[Array[Double]]
  values : Array[Double]
  gradient : Array[Double]
  hessian : Array[Double]
  implicit_hessian : Array[Double]
  bmat : Array[Array[Double]]
  zmat : Array[Array[Double]]
  best : Int32
  evaluations : Int32
  stop : PreliminaryStop
}

///|
fn valid_displacement(actual : Double, expected : Double) -> Bool {
  if actual == expected {
    return true
  }
  actual.is_finite() &&
  expected.is_finite() &&
  (actual - expected).abs() <= 2.0e-15 * expected.abs().max(1.0)
}

///|
/// Build BOBYQA's initial model at an adjusted base. Matrix arrays are
/// column-major; `best` is a zero-based interpolation-point index.
/// Entries beyond `evaluations` have not been sampled when initialization
/// stops early.
pub fn preliminary_model(
  initial : AdjustedInitial,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  radius : Double,
  interpolation_points : Int32,
  evaluate : (ArrayView[Double]) -> Double raise,
  max_evaluations~ : Int32,
  stop_value? : Double,
) -> PreliminaryModel raise {
  let base = initial.point
  let n = base.length()
  let npt = interpolation_points
  let wide_n = n.to_int64()
  let wide_npt = npt.to_int64()
  let hessian_size = wide_n * (wide_n + 1L) / 2L
  let maximum_points = (wide_n + 1L) * (wide_n + 2L) / 2L
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    wide_npt < wide_n + 2L ||
    wide_npt > maximum_points ||
    hessian_size > 2147483647L ||
    wide_npt + wide_n > 2147483647L ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    max_evaluations <= 0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA initialization options",
    )
  }
  if stop_value is Some(target) && !target.is_finite() {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA stop value")
  }
  let sl = initial.lower_displacement
  let su = initial.upper_displacement
  if sl.length() != n || su.length() != n {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA bound displacement dimensions",
    )
  }
  for j in 0..<n {
    if !base[j].is_finite() ||
      lower[j].is_nan() ||
      upper[j].is_nan() ||
      base[j] < lower[j] ||
      base[j] > upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA initial bounds")
    }
    let expected_lower = lower[j] - base[j]
    let expected_upper = upper[j] - base[j]
    if (lower[j].is_finite() && !expected_lower.is_finite()) ||
      (upper[j].is_finite() && !expected_upper.is_finite()) {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA bound displacement overflow",
      )
    }
    if !valid_displacement(sl[j], expected_lower) ||
      !valid_displacement(su[j], expected_upper) {
      raise @common.OptimizeError::InvalidInput(
        "invalid BOBYQA bound displacement",
      )
    }
    if upper[j] - lower[j] < 2.0 * radius ||
      (sl[j] != 0.0 && sl[j] > -radius) ||
      (su[j] != 0.0 && su[j] < radius) {
      raise @common.OptimizeError::InvalidInput(
        "BOBYQA base must be adjusted for its radius",
      )
    }
  }
  let radius_squared = radius * radius
  let reciprocal = 1.0 / radius_squared
  if !radius_squared.is_finite() ||
    radius_squared == 0.0 ||
    !reciprocal.is_finite() {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA initialization radius overflow",
    )
  }
  let ndim = npt + n
  let xpt = [ for _ in 0..<n => Array::make(npt, 0.0) ]
  let fval = Array::make(npt, 0.0)
  let gradient = Array::make(n, 0.0)
  let hessian = Array::make(hessian_size.to_int(), 0.0)
  let pq = Array::make(npt, 0.0)
  let bmat = [ for _ in 0..<n => Array::make(ndim, 0.0) ]
  let zmat = [ for _ in 0..<(npt - n - 1) => Array::make(npt, 0.0) ]
  let mut best = 0
  let mut fbeg = 0.0
  let mut stepa = 0.0
  let mut stepb = 0.0
  let mut stop = Initialized
  let mut evaluations = 0
  for k in 0..<npt {
    let nfx = k - n
    let mut ipt = 0
    let mut jpt = 0
    if k <= 2 * n {
      if k >= 1 && k <= n {
        let axis = k - 1
        stepa = if su[axis] == 0.0 { -radius } else { radius }
        xpt[axis][k] = stepa
      } else if k > n {
        let axis = nfx - 1
        stepa = xpt[axis][k - n]
        stepb = -radius
        if sl[axis] == 0.0 {
          stepb = (2.0 * radius).min(su[axis])
        }
        if su[axis] == 0.0 {
          stepb = (-2.0 * radius).max(sl[axis])
        }
        xpt[axis][k] = stepb
      }
    } else {
      let mut itemp = (k - n - 1) / n
      jpt = k - itemp * n - n
      ipt = jpt + itemp
      if ipt > n {
        itemp = jpt
        jpt = ipt - n
        ipt = itemp
      }
      xpt[ipt - 1][k] = xpt[ipt - 1][ipt]
      xpt[jpt - 1][k] = xpt[jpt - 1][jpt]
    }
    let x = [
      for j in 0..<n => {
        let mut current = (base[j] + xpt[j][k]).max(lower[j]).min(upper[j])
        if xpt[j][k] == sl[j] {
          current = lower[j]
        }
        if xpt[j][k] == su[j] {
          current = upper[j]
        }
        current
      }
    ]
    if x.any(value => !value.is_finite()) {
      raise @common.OptimizeError::NumericalFailure("BOBYQA point overflow")
    }
    let f = evaluate(x)
    if !f.is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "invalid BOBYQA objective value",
      )
    }
    evaluations += 1
    fval[k] = f
    if k == 0 {
      fbeg = f
    } else if f < fval[best] {
      best = k
    }
    if k <= 2 * n {
      if k >= 1 && k <= n {
        let axis = k - 1
        gradient[axis] = (f - fbeg) / stepa
        if npt < k + 1 + n {
          bmat[axis][0] = -1.0 / stepa
          bmat[axis][k] = 1.0 / stepa
          bmat[axis][npt + axis] = -0.5 * radius_squared
        }
      } else if k > n {
        let axis = nfx - 1
        let wide_nfx = nfx.to_int64()
        let hindex = (wide_nfx * (wide_nfx + 1L) / 2L - 1L).to_int()
        let temp = (f - fbeg) / stepb
        let diff = stepb - stepa
        hessian[hindex] = 2.0 * (temp - gradient[axis]) / diff
        gradient[axis] = (gradient[axis] * stepb - temp * stepa) / diff
        if stepa * stepb < 0.0 && f < fval[k - n] {
          fval[k] = fval[k - n]
          fval[k - n] = f
          if best == k {
            best = k - n
          }
          xpt[axis][k - n] = stepb
          xpt[axis][k] = stepa
        }
        bmat[axis][0] = -(stepa + stepb) / (stepa * stepb)
        bmat[axis][k] = -0.5 / xpt[axis][k - n]
        bmat[axis][k - n] = -bmat[axis][0] - bmat[axis][k]
        zmat[axis][0] = 2.0.sqrt() / (stepa * stepb)
        zmat[axis][k] = 0.5.sqrt() / radius_squared
        zmat[axis][k - n] = -zmat[axis][0] - zmat[axis][k]
      }
    } else {
      let wide_ipt = ipt.to_int64()
      let hindex = (wide_ipt * (wide_ipt - 1L) / 2L + jpt.to_int64() - 1L).to_int()
      let column = nfx - 1
      zmat[column][0] = reciprocal
      zmat[column][k] = reciprocal
      zmat[column][ipt] = -reciprocal
      zmat[column][jpt] = -reciprocal
      let temp = xpt[ipt - 1][k] * xpt[jpt - 1][k]
      hessian[hindex] = (fbeg - fval[ipt] - fval[jpt] + f) / temp
    }
    if gradient.any(value => !value.is_finite()) ||
      hessian.any(value => !value.is_finite()) ||
      bmat.any(column => column.any(value => !value.is_finite())) ||
      zmat.any(column => column.any(value => !value.is_finite())) {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA initial model overflow",
      )
    }
    if stop_value is Some(target) && f < target {
      stop = StopValue
      break
    }
    if evaluations >= max_evaluations {
      stop = EvaluationLimit
      break
    }
  }
  {
    base: base.copy(),
    points: xpt,
    values: fval,
    gradient,
    hessian,
    implicit_hessian: pq,
    bmat,
    zmat,
    best,
    evaluations,
    stop,
  }
}
