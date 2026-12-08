// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct BaseShift {
  base : Array[Double]
  points : Array[Array[Double]]
  gradient : Array[Double]
  hessian : Array[Double]
  bmat : Array[Array[Double]]
}

///|
/// Shift the model origin to its current center, preserving the interpolant.
pub fn shift_base(
  model : QuadraticModel,
  base : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
) -> BaseShift raise @common.OptimizeError {
  let npt = validate_interpolation_geometry(
    model.points,
    model.center,
    bmat,
    zmat,
    idz,
  )
  let n = model.center.length()
  validate_quadratic(model, model.center)
  if base.length() != n || base.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA model base")
  }
  let xopt = model.center
  let points = [ for column in model.points => column.copy() ]
  let b = [ for column in bmat => column.copy() ]
  let gradient = model.gradient.copy()
  let hessian = model.hessian.copy()
  let work = Array::make(npt.max(n), 0.0)
  let vlag = Array::make(n, 0.0)
  let point_work = Array::make(npt, 0.0)
  let mut xoptsq = 0.0
  for value in xopt {
    xoptsq += value * value
  }
  let tempq = xoptsq * 0.25
  for k in 0..<npt {
    let mut sum = 0.0
    for i in 0..<n {
      sum += points[i][k] * xopt[i]
    }
    let temp = model.implicit_hessian[k] * sum
    sum -= 0.5 * xoptsq
    point_work[k] = sum
    for i in 0..<n {
      gradient[i] += temp * points[i][k]
      points[i][k] -= 0.5 * xopt[i]
      vlag[i] = b[i][k]
      work[i] = sum * points[i][k] + tempq * xopt[i]
      for j in 0..<=i {
        b[j][npt + i] += vlag[i] * work[j] + work[i] * vlag[j]
      }
    }
  }
  for k in 0..<zmat.length() {
    let mut sumz = 0.0
    for i in 0..<npt {
      sumz += zmat[k][i]
      work[i] = point_work[i] * zmat[k][i]
    }
    for j in 0..<n {
      let mut sum = tempq * sumz * xopt[j]
      for i in 0..<npt {
        sum += work[i] * points[j][i]
      }
      vlag[j] = sum
      if k + 1 < idz {
        sum = -sum
      }
      for i in 0..<npt {
        b[j][i] += sum * zmat[k][i]
      }
    }
    for i in 0..<n {
      let temp = if k + 1 < idz { -vlag[i] } else { vlag[i] }
      for j in 0..<=i {
        b[j][npt + i] += temp * vlag[j]
      }
    }
  }
  let mut ih = 0
  for j in 0..<n {
    work[j] = 0.0
    for k in 0..<npt {
      work[j] += model.implicit_hessian[k] * points[j][k]
      points[j][k] -= 0.5 * xopt[j]
    }
    for i in 0..<=j {
      if i < j {
        gradient[j] += hessian[ih] * xopt[i]
      }
      gradient[i] += hessian[ih] * xopt[j]
      hessian[ih] += work[i] * xopt[j] + xopt[i] * work[j]
      b[j][npt + i] = b[i][npt + j]
      ih += 1
    }
  }
  let next_base = [ for j in 0..<n => base[j] + xopt[j] ]
  check_finite(next_base)
  check_finite(gradient)
  check_finite(hessian)
  for column in points {
    check_finite(column)
  }
  for column in b {
    check_finite(column)
  }
  { base: next_base, points, gradient, hessian, bmat: b, }
}
