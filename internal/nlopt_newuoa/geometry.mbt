// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct GeometryStep {
  step : Array[Double]
  alpha : Double
}

///|
priv struct GeometryInitial {
  d : Array[Double]
  gc : Array[Double]
  gd : Array[Double]
  s : Array[Double]
  hcol : Array[Double]
  alpha : Double
}

///|
fn validate_interpolation_geometry(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
) -> Int32 raise @common.OptimizeError {
  let n = center.length()
  let npt = if points.is_empty() { 0 } else { points[0].length() }
  let nptm = npt - n - 1
  if n == 0 ||
    nptm <= 0 ||
    npt.to_int64() + n.to_int64() > 2147483647L ||
    points.length() != n ||
    bmat.length() != n ||
    zmat.length() != nptm ||
    idz < 1 ||
    idz > nptm + 1 ||
    center.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA geometry input")
  }
  for column in points {
    if column.length() != npt || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput(
        "invalid NEWUOA geometry points",
      )
    }
  }
  for column in bmat {
    if column.length() != npt + n || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid NEWUOA geometry BMAT")
    }
  }
  for column in zmat {
    if column.length() != npt || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid NEWUOA geometry ZMAT")
    }
  }
  npt
}

///|
fn geometry_initial(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  replacement : Int32,
  radius : Double,
) -> GeometryInitial raise @common.OptimizeError {
  let npt = validate_interpolation_geometry(points, center, bmat, zmat, idz)
  let n = center.length()
  let nptm = npt - n - 1
  if replacement < 0 ||
    replacement >= npt ||
    !radius.is_finite() ||
    radius <= 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA geometry input")
  }
  let hcol = Array::make(npt, 0.0)
  for j in 0..<nptm {
    let temp = if j + 1 < idz {
      -zmat[j][replacement]
    } else {
      zmat[j][replacement]
    }
    for k in 0..<npt {
      hcol[k] += temp * zmat[j][k]
    }
  }
  check_finite(hcol)
  let alpha = hcol[replacement]
  let d = [ for i in 0..<n => points[i][replacement] - center[i] ]
  let gc = [ for i in 0..<n => bmat[i][replacement] ]
  let gd = Array::make(n, 0.0)
  let mut dd = 0.0
  for value in d {
    dd += value * value
  }
  for k in 0..<npt {
    let mut temp = 0.0
    let mut sum = 0.0
    for j in 0..<n {
      temp += points[j][k] * center[j]
      sum += points[j][k] * d[j]
    }
    temp *= hcol[k]
    sum *= hcol[k]
    for i in 0..<n {
      gc[i] += temp * points[i][k]
      gd[i] += sum * points[i][k]
    }
  }
  let mut gg = 0.0
  let mut sp = 0.0
  let mut dhd = 0.0
  for i in 0..<n {
    gg += gc[i] * gc[i]
    sp += d[i] * gc[i]
    dhd += d[i] * gd[i]
  }
  let delsq = radius * radius
  let mut scale = radius / dd.sqrt()
  if sp * dhd < 0.0 {
    scale = -scale
  }
  let mut temp = 0.0
  if sp * sp > dd * 0.99 * gg {
    temp = 1.0
  }
  let tau = scale * (sp.abs() + 0.5 * scale * dhd.abs())
  if gg * delsq < tau * 0.01 * tau {
    temp = 1.0
  }
  check_finite([dd, gg, sp, dhd, delsq, scale, tau])
  let s = Array::make(n, 0.0)
  for i in 0..<n {
    d[i] *= scale
    gd[i] *= scale
    s[i] = gc[i] + temp * gd[i]
  }
  check_finite(d)
  check_finite(gc)
  check_finite(gd)
  check_finite(s)
  { d, gc, gd, s, hcol, alpha, }
}

///|
/// Maximize the modulus of a NEWUOA Lagrange function on a trust sphere.
pub fn unbounded_geometry_step(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  replacement : Int32,
  radius : Double,
) -> GeometryStep raise @common.OptimizeError {
  let initial = geometry_initial(
    points, center, bmat, zmat, idz, replacement, radius,
  )
  let n = center.length()
  let npt = initial.hcol.length()
  let d = initial.d
  let gc = initial.gc
  let gd = initial.gd
  let s = initial.s
  let hcol = initial.hcol
  let mut iterc = 0
  for ;; {
    iterc += 1
    let mut dd = 0.0
    let mut sp = 0.0
    let mut ss = 0.0
    for i in 0..<n {
      dd += d[i] * d[i]
      sp += d[i] * s[i]
      ss += s[i] * s[i]
    }
    let determinant = dd * ss - sp * sp
    check_finite([dd, sp, ss, determinant])
    if determinant <= dd * 1.0e-8 * ss {
      break
    }
    let denom = determinant.sqrt()
    let w = Array::make(n, 0.0)
    for i in 0..<n {
      s[i] = (dd * s[i] - sp * d[i]) / denom
    }
    for k in 0..<npt {
      let mut sum = 0.0
      for j in 0..<n {
        sum += points[j][k] * s[j]
      }
      sum *= hcol[k]
      for i in 0..<n {
        w[i] += sum * points[i][k]
      }
    }
    let mut cf1 = 0.0
    let mut cf2 = 0.0
    let mut cf3 = 0.0
    let mut cf4 = 0.0
    let mut cf5 = 0.0
    for i in 0..<n {
      cf1 += s[i] * w[i]
      cf2 += d[i] * gc[i]
      cf3 += s[i] * gc[i]
      cf4 += d[i] * gd[i]
      cf5 += s[i] * gd[i]
    }
    cf1 *= 0.5
    cf4 = 0.5 * cf4 - cf1
    let taubeg = cf1 + cf2 + cf4
    let mut taumax = taubeg
    let mut tauold = taubeg
    let mut isave = 0
    let mut before = 0.0
    let mut after = 0.0
    let angle_step = @math.atan(1.0) * 8.0 / 50.0
    for i in 1..<=49 {
      let angle = i.to_double() * angle_step
      let cth = @math.cos(angle)
      let sth = @math.sin(angle)
      let tau = cf1 + (cf2 + cf4 * cth) * cth + (cf3 + cf5 * cth) * sth
      check_finite([tau])
      if tau.abs() > taumax.abs() {
        taumax = tau
        isave = i
        before = tauold
      } else if i == isave + 1 {
        after = tau
      }
      tauold = tau
    }
    if isave == 0 {
      before = tauold
    }
    if isave == 49 {
      after = taubeg
    }
    let mut adjustment = 0.0
    if before != after {
      before -= taumax
      after -= taumax
      adjustment = 0.5 * (before - after) / (before + after)
    }
    let angle = angle_step * (isave.to_double() + adjustment)
    let cth = @math.cos(angle)
    let sth = @math.sin(angle)
    let tau = cf1 + (cf2 + cf4 * cth) * cth + (cf3 + cf5 * cth) * sth
    for i in 0..<n {
      d[i] = cth * d[i] + sth * s[i]
      gd[i] = cth * gd[i] + sth * w[i]
      s[i] = gc[i] + gd[i]
    }
    check_finite([tau])
    check_finite(d)
    check_finite(gd)
    check_finite(s)
    if tau.abs() <= taubeg.abs() * 1.1 || iterc >= n {
      break
    }
  }
  { step: d, alpha: initial.alpha, }
}
