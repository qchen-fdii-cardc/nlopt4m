// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum InitialStop {
  Initialized
  StopValue
  EvaluationLimit
}

///|
pub(all) struct InitialModel {
  base : Array[Double]
  points : Array[Array[Double]]
  values : Array[Double]
  gradient : Array[Double]
  hessian : Array[Double]
  implicit_hessian : Array[Double]
  bmat : Array[Array[Double]]
  zmat : Array[Array[Double]]
  best : Int32
  best_point : Array[Double]
  best_value : Double
  evaluations : Int32
  stop : InitialStop
}

///|
/// Build a NEWUOA initial model, or report an early objective stop.
/// When the target is reached, the terminating sample is returned in
/// `best_point` and `best_value` but is not incorporated into the model,
/// matching the upstream stop-before-update ordering. An incomplete model
/// must not be used by the iterative solver.
pub fn initialize(
  initial : ArrayView[Double],
  npt : Int32,
  radius : Double,
  lower : ArrayView[Double]?,
  upper : ArrayView[Double]?,
  objective : (ArrayView[Double]) -> Double raise,
  max_evaluations~ : Int32 = 2147483647,
  stop_value? : Double,
) -> InitialModel raise {
  let n = initial.length()
  let wide_n = n.to_int64()
  let wide_npt = npt.to_int64()
  if n < 2 ||
    wide_npt < wide_n + 2L ||
    wide_npt > (wide_n + 1L) * (wide_n + 2L) / 2L ||
    wide_npt + wide_n > 2147483647L ||
    wide_n * (wide_n + 1L) / 2L > 2147483647L ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    initial.any(value => !value.is_finite()) ||
    max_evaluations <= 0 ||
    (stop_value is Some(target) && !target.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA initial model")
  }
  match (lower, upper) {
    (None, None) => ()
    (Some(lb), Some(ub)) =>
      if lb.length() != n || ub.length() != n {
        raise @common.OptimizeError::InvalidInput("invalid NEWUOA bounds")
      } else {
        for i in 0..<n {
          if lb[i].is_nan() ||
            ub[i].is_nan() ||
            initial[i] < lb[i] ||
            initial[i] > ub[i] {
            raise @common.OptimizeError::InvalidInput("invalid NEWUOA bounds")
          }
        }
      }
    _ => raise @common.OptimizeError::InvalidInput("incomplete NEWUOA bounds")
  }
  let rhosq = radius * radius
  let recip = 1.0 / rhosq
  let reciq = 0.5.sqrt() / rhosq
  check_finite([rhosq, recip, reciq])
  let ndim = npt + n
  let nptm = npt - n - 1
  let points = [ for _ in 0..<n => Array::make(npt, 0.0) ]
  let values = Array::make(npt, 0.0)
  let gradient = Array::make(n, 0.0)
  let hessian = Array::make((wide_n * (wide_n + 1L) / 2L).to_int(), 0.0)
  let implicit_hessian = Array::make(npt, 0.0)
  let bmat = [ for _ in 0..<n => Array::make(ndim, 0.0) ]
  let zmat = [ for _ in 0..<nptm => Array::make(npt, 0.0) ]
  let mut best = 0
  let mut fbeg = 0.0
  let mut best_value = 0.0
  let mut best_point = initial.to_owned()
  let mut evaluations = 0
  let mut stop = Initialized
  for index in 0..<npt {
    if evaluations >= max_evaluations {
      stop = EvaluationLimit
      break
    }
    let nfm = index
    let nfmm = nfm - n
    let mut ipt = 0
    let mut jpt = 0
    let mut xipt = 0.0
    let mut xjpt = 0.0
    if nfm >= 1 && nfm <= n {
      points[nfm - 1][index] = radius
    } else if nfm > n && nfm <= 2 * n {
      points[nfmm - 1][index] = -radius
    } else if nfm > 2 * n {
      let mut itemp = (nfmm - 1) / n
      jpt = nfm - itemp * n - n
      ipt = jpt + itemp
      if ipt > n {
        itemp = jpt
        jpt = ipt - n
        ipt = itemp
      }
      xipt = if values[ipt + n] < values[ipt] { -radius } else { radius }
      xjpt = if values[jpt + n] < values[jpt] { -radius } else { radius }
      points[ipt - 1][index] = xipt
      points[jpt - 1][index] = xjpt
    }
    let x = [ for j in 0..<n => initial[j] + points[j][index] ]
    check_finite(x)
    match (lower, upper) {
      (Some(lb), Some(ub)) =>
        for j in 0..<n {
          x[j] = x[j].max(lb[j]).min(ub[j])
        }
      _ => ()
    }
    let value = objective(x)
    if !value.is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "invalid NEWUOA objective value",
      )
    }
    if evaluations == 0 || value < best_value {
      best_value = value
      best_point = x.copy()
    }
    evaluations += 1
    if stop_value is Some(target) && value < target {
      stop = StopValue
      break
    }
    values[index] = value
    if index == 0 {
      fbeg = value
    } else if value < values[best] {
      best = index
    }
    if nfm >= 1 && nfm <= n {
      let axis = nfm - 1
      gradient[axis] = (value - fbeg) / radius
      if npt.to_int64() < nfm.to_int64() + 1L + wide_n {
        bmat[axis][0] = -1.0 / radius
        bmat[axis][index] = 1.0 / radius
        bmat[axis][npt + axis] = -0.5 * rhosq
      }
    } else if nfm > n && nfm <= 2 * n {
      let axis = nfmm - 1
      bmat[axis][index - n] = 0.5 / radius
      bmat[axis][index] = -0.5 / radius
      zmat[axis][0] = -reciq - reciq
      zmat[axis][index - n] = reciq
      zmat[axis][index] = reciq
      let wide_axis = nfmm.to_int64()
      let h = (wide_axis * (wide_axis + 1L) / 2L - 1L).to_int()
      let temp = (fbeg - value) / radius
      hessian[h] = (gradient[axis] - temp) / radius
      gradient[axis] = 0.5 * (gradient[axis] + temp)
    } else if nfm > 2 * n {
      let wide_ipt = ipt.to_int64()
      let h = (wide_ipt * (wide_ipt - 1L) / 2L + jpt.to_int64() - 1L).to_int()
      if xipt < 0.0 {
        ipt += n
      }
      if xjpt < 0.0 {
        jpt += n
      }
      let column = nfmm - 1
      zmat[column][0] = recip
      zmat[column][index] = recip
      zmat[column][ipt] = -recip
      zmat[column][jpt] = -recip
      hessian[h] = (fbeg - values[ipt] - values[jpt] + value) / (xipt * xjpt)
    }
  }
  check_finite(gradient)
  check_finite(hessian)
  for column in bmat {
    check_finite(column)
  }
  for column in zmat {
    check_finite(column)
  }
  {
    base: initial.to_owned(),
    points,
    values,
    gradient,
    hessian,
    implicit_hessian,
    bmat,
    zmat,
    best,
    best_point,
    best_value,
    evaluations,
    stop,
  }
}
