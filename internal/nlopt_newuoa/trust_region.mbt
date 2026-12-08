// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct TrustRegionStep {
  step : Array[Double]
  minimum_curvature : Double
}

///|
/// Solve the unbounded NEWUOA quadratic trust-region subproblem.
pub fn unbounded_trust_region(
  model : QuadraticModel,
  radius : Double,
) -> TrustRegionStep raise @common.OptimizeError {
  if !radius.is_finite() || radius <= 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA trust radius")
  }
  let n = model.center.length()
  validate_quadratic(model, model.center)
  let product = hessian_product(model, model.center)
  let g = [ for i in 0..<n => model.gradient[i] + product[i] ]
  check_finite(g)
  let step = Array::make(n, 0.0)
  let hs = Array::make(n, 0.0)
  let d = [ for value in g => -value ]
  let delsq = radius * radius
  let mut dd = 0.0
  for value in d {
    dd += value * value
  }
  check_finite([delsq, dd])
  if dd == 0.0 {
    return { step, minimum_curvature: 0.0, }
  }
  let mut curvature = 0.0
  let mut ds = 0.0
  let mut ss = 0.0
  let mut gg = dd
  let ggbeg = gg
  let mut qred = 0.0
  let mut iterc = 0
  for ;; {
    iterc += 1
    let remaining = delsq - ss
    let root = (ds * ds + dd * remaining).sqrt()
    let bstep = remaining / (ds + root)
    check_finite([root, bstep])
    let hd = hessian_product(model, d)
    let mut dhd = 0.0
    for i in 0..<n {
      dhd += d[i] * hd[i]
    }
    check_finite([dhd])
    let mut alpha = bstep
    if dhd > 0.0 {
      let temp = dhd / dd
      if iterc == 1 {
        curvature = temp
      }
      curvature = curvature.min(temp)
      alpha = alpha.min(gg / dhd)
    }
    let qadd = alpha * (gg - 0.5 * alpha * dhd)
    qred += qadd
    let ggsav = gg
    gg = 0.0
    for i in 0..<n {
      step[i] += alpha * d[i]
      hs[i] += alpha * hd[i]
      let temp = g[i] + hs[i]
      gg += temp * temp
    }
    check_finite([alpha, qadd, qred, gg])
    check_finite(step)
    check_finite(hs)
    if alpha < bstep {
      if qadd <= qred * 0.01 || gg <= ggbeg * 1.0e-4 || iterc == n {
        return { step, minimum_curvature: curvature, }
      }
      let temp = gg / ggsav
      dd = 0.0
      ds = 0.0
      ss = 0.0
      for i in 0..<n {
        d[i] = temp * d[i] - g[i] - hs[i]
        dd += d[i] * d[i]
        ds += d[i] * step[i]
        ss += step[i] * step[i]
      }
      check_finite([dd, ds, ss])
      if ds <= 0.0 {
        return { step, minimum_curvature: curvature, }
      }
      if ss < delsq {
        continue
      }
    }
    break
  }
  curvature = 0.0
  for ;; {
    if gg <= ggbeg * 1.0e-4 {
      break
    }
    let mut sg = 0.0
    let mut shs = 0.0
    for i in 0..<n {
      sg += step[i] * g[i]
      shs += step[i] * hs[i]
    }
    let sgk = sg + shs
    let angtest = sgk / (gg * delsq).sqrt()
    check_finite([sg, shs, angtest])
    if angtest <= -0.99 {
      break
    }
    iterc += 1
    let temp = (delsq * gg - sgk * sgk).sqrt()
    let tempa = delsq / temp
    let tempb = sgk / temp
    check_finite([tempa, tempb])
    for i in 0..<n {
      d[i] = tempa * (g[i] + hs[i]) - tempb * step[i]
    }
    let hd = hessian_product(model, d)
    let mut dg = 0.0
    let mut dhd = 0.0
    let mut dhs = 0.0
    for i in 0..<n {
      dg += d[i] * g[i]
      dhd += hd[i] * d[i]
      dhs += hd[i] * step[i]
    }
    let cf = 0.5 * (shs - dhd)
    let qbeg = sg + cf
    let mut qsav = qbeg
    let mut qmin = qbeg
    let mut isave = 0
    let mut before = 0.0
    let mut after = 0.0
    let angle_step = @math.atan(1.0) * 8.0 / 50.0
    for i in 1..<=49 {
      let angle = i.to_double() * angle_step
      let cth = @math.cos(angle)
      let sth = @math.sin(angle)
      let qnew = (sg + cf * cth) * cth + (dg + dhs * cth) * sth
      check_finite([qnew])
      if qnew < qmin {
        qmin = qnew
        isave = i
        before = qsav
      } else if i == isave + 1 {
        after = qnew
      }
      qsav = qnew
    }
    if isave == 0 {
      before = qsav
    }
    if isave == 49 {
      after = qbeg
    }
    let mut adjustment = 0.0
    if before != after {
      before -= qmin
      after -= qmin
      adjustment = 0.5 * (before - after) / (before + after)
    }
    let angle = angle_step * (isave.to_double() + adjustment)
    let cth = @math.cos(angle)
    let sth = @math.sin(angle)
    let reduc = qbeg - (sg + cf * cth) * cth - (dg + dhs * cth) * sth
    gg = 0.0
    for i in 0..<n {
      step[i] = cth * step[i] + sth * d[i]
      hs[i] = cth * hs[i] + sth * hd[i]
      let next = g[i] + hs[i]
      gg += next * next
    }
    qred += reduc
    let ratio = reduc / qred
    check_finite(step)
    check_finite(hs)
    check_finite([gg, qred, ratio])
    if iterc >= n || ratio <= 0.01 {
      break
    }
  }
  { step, minimum_curvature: curvature, }
}
