// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum RescuePoint {
  Original
  Center
  First(Int32)
  Second(Int32)
  Cross(Int32, Int32)
}

///|
pub(all) struct RescueSetup {
  model : QuadraticModel
  base : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  first_steps : Array[Double]
  second_steps : Array[Double]
  identifiers : Array[RescuePoint]
  distances : Array[Double]
  distance_increment : Double
}

///|
/// Prepare the provisional interpolation geometry for BOBYQA model rescue.
pub fn rescue_setup(
  model : QuadraticModel,
  base : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  radius : Double,
) -> RescueSetup raise @common.OptimizeError {
  let state = model.interpolation
  validate_lagrange(state)
  let n = state.point.length()
  let npt = state.points[0].length()
  let wide_n = n.to_int64()
  if npt.to_int64() > (wide_n + 1L) * (wide_n + 2L) / 2L ||
    base.length() != n ||
    lower.length() != n ||
    upper.length() != n ||
    model.values.length() != npt ||
    model.gradient.length() != n ||
    model.hessian.length().to_int64() != wide_n * (wide_n + 1L) / 2L ||
    model.implicit_hessian.length() != npt ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    base.any(x => !x.is_finite()) ||
    model.values.any(x => !x.is_finite()) ||
    model.gradient.any(x => !x.is_finite()) ||
    model.hessian.any(x => !x.is_finite()) ||
    model.implicit_hessian.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA rescue model")
  }
  for j in 0..<n {
    if lower[j].is_nan() ||
      upper[j].is_nan() ||
      lower[j] > state.point[j] ||
      state.point[j] > upper[j] ||
      lower[j] == upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA rescue bounds")
    }
  }
  let points = [ for column in state.points => column.copy() ]
  let distances = Array::make(npt, 0.0)
  let mut increment = 0.0
  let mut sum_implicit = 0.0
  for k in 0..<npt {
    for j in 0..<n {
      points[j][k] -= state.point[j]
      distances[k] += points[j][k] * points[j][k]
    }
    sum_implicit += model.implicit_hessian[k]
    increment = increment.max(distances[k])
  }
  let hessian = model.hessian.copy()
  let work = Array::make(n, 0.0)
  let mut ih = 0
  for j in 0..<n {
    work[j] = 0.5 * sum_implicit * state.point[j]
    for k in 0..<npt {
      work[j] += model.implicit_hessian[k] * points[j][k]
    }
    for i in 0..<=j {
      hessian[ih] += work[i] * state.point[j] + work[j] * state.point[i]
      ih += 1
    }
  }
  let shifted_base = Array::make(n, 0.0)
  let sl = Array::make(n, 0.0)
  let su = Array::make(n, 0.0)
  let first = Array::make(n, 0.0)
  let second = Array::make(n, 0.0)
  for j in 0..<n {
    shifted_base[j] = base[j] + state.point[j]
    sl[j] = lower[j] - state.point[j]
    su[j] = upper[j] - state.point[j]
    if (lower[j].is_finite() && !sl[j].is_finite()) ||
      (upper[j].is_finite() && !su[j].is_finite()) {
      raise @common.OptimizeError::NumericalFailure(
        "BOBYQA rescue bound displacement overflow",
      )
    }
    first[j] = radius.min(su[j])
    second[j] = (-radius).max(sl[j])
    if first[j] + second[j] < 0.0 {
      let temp = first[j]
      first[j] = second[j]
      second[j] = temp
    }
    if second[j].abs() < 0.5 * first[j].abs() {
      second[j] = 0.5 * first[j]
    }
    if first[j] == 0.0 || second[j] == 0.0 || first[j] == second[j] {
      raise @common.OptimizeError::NumericalFailure(
        "degenerate BOBYQA rescue directions",
      )
    }
  }
  let bmat = [ for _ in 0..<n => Array::make(npt + n, 0.0) ]
  let zmat = [ for _ in 0..<(npt - n - 1) => Array::make(npt, 0.0) ]
  let identifiers : Array[RescuePoint] = Array::make(npt, Center)
  for j in 0..<n {
    let jp = j + 1
    let jpn = jp + n
    identifiers[jp] = First(j)
    if jpn < npt {
      identifiers[jpn] = Second(j)
      let temp = 1.0 / (first[j] - second[j])
      bmat[j][jp] = -temp + 1.0 / first[j]
      bmat[j][jpn] = temp + 1.0 / second[j]
      bmat[j][0] = -bmat[j][jp] - bmat[j][jpn]
      zmat[j][0] = 2.0.sqrt() / (first[j] * second[j]).abs()
      zmat[j][jp] = zmat[j][0] * second[j] * temp
      zmat[j][jpn] = -zmat[j][0] * first[j] * temp
    } else {
      bmat[j][0] = -1.0 / first[j]
      bmat[j][jp] = 1.0 / first[j]
      bmat[j][npt + j] = -0.5 * first[j] * first[j]
    }
  }
  let np = n + 1
  for k in (2 * np - 1)..<npt {
    let fortran_k = k + 1
    let iw = (fortran_k - np - 1) / n
    let ip = fortran_k - np - iw * n
    let mut iq = ip + iw
    if iq > n {
      iq -= n
    }
    let p = ip - 1
    let q = iq - 1
    identifiers[k] = Cross(p, q)
    let temp = 1.0 / (first[p] * first[q])
    let column = k - np
    zmat[column][0] = temp
    zmat[column][ip] = -temp
    zmat[column][iq] = -temp
    zmat[column][k] = temp
  }
  let best = state.best
  for column in bmat {
    let temp = column[0]
    column[0] = column[best]
    column[best] = temp
  }
  for column in zmat {
    let temp = column[0]
    column[0] = column[best]
    column[best] = temp
  }
  identifiers[0] = identifiers[best]
  identifiers[best] = Original
  distances[best] = 0.0
  check_lagrange_values(distances)
  check_lagrange_values([sum_implicit, increment])
  check_lagrange_values(shifted_base)
  check_lagrange_values(first)
  check_lagrange_values(second)
  check_lagrange_values(hessian)
  for column in points {
    check_lagrange_values(column)
  }
  for column in bmat {
    check_lagrange_values(column)
  }
  for column in zmat {
    check_lagrange_values(column)
  }
  {
    model: {
      interpolation: { points, point: Array::make(n, 0.0), bmat, zmat, best, },
      values: model.values.copy(),
      gradient: model.gradient.copy(),
      hessian,
      implicit_hessian: model.implicit_hessian.copy(),
    },
    base: shifted_base,
    lower: sl,
    upper: su,
    first_steps: first,
    second_steps: second,
    identifiers,
    distances,
    distance_increment: increment,
  }
}
