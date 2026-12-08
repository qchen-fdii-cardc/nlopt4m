// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct DenominatorRepair {
  step : Array[Double]
  w : Array[Double]
  vlag : Array[Double]
  beta : Double
}

///|
fn denominator_angles(angle : Double) -> Array[Double] {
  let par = Array::make(9, 0.0)
  par[0] = 1.0
  par[1] = @math.cos(angle)
  par[2] = @math.sin(angle)
  for j in [3, 5, 7] {
    par[j] = par[1] * par[j - 2] - par[2] * par[j - 1]
    par[j + 1] = par[1] * par[j - 1] + par[2] * par[j - 2]
  }
  par
}

///|
/// Repair cancellation in the NEWUOA interpolation-update denominator.
pub fn repair_denominator(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  best : Int32,
  replacement : Int32,
  step : ArrayView[Double],
  base : ArrayView[Double],
  lower : ArrayView[Double]?,
  upper : ArrayView[Double]?,
) -> DenominatorRepair raise @common.OptimizeError {
  let npt = validate_interpolation_geometry(points, center, bmat, zmat, idz)
  let n = center.length()
  let ndim = npt + n
  if best < 0 ||
    best >= npt ||
    replacement < 0 ||
    replacement >= npt ||
    step.length() != n ||
    base.length() != n ||
    step.any(value => !value.is_finite()) ||
    base.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid NEWUOA denominator input",
    )
  }
  match (lower, upper) {
    (None, None) => ()
    (Some(lb), Some(ub)) =>
      if lb.length() != n || ub.length() != n {
        raise @common.OptimizeError::InvalidInput("invalid NEWUOA bounds")
      } else {
        for i in 0..<n {
          if lb[i].is_nan() || ub[i].is_nan() || lb[i] > ub[i] {
            raise @common.OptimizeError::InvalidInput("invalid NEWUOA bounds")
          }
        }
      }
    _ => raise @common.OptimizeError::InvalidInput("incomplete NEWUOA bounds")
  }
  let hcol = Array::make(npt, 0.0)
  for j in 0..<zmat.length() {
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
  let d = step.to_owned()
  let s = [ for i in 0..<n => points[i][replacement] - center[i] ]
  let mut dd = 0.0
  let mut ds = 0.0
  let mut ss = 0.0
  for i in 0..<n {
    dd += d[i] * d[i]
    ds += d[i] * s[i]
    ss += s[i] * s[i]
  }
  check_finite([dd, ds, ss])
  if ds * ds > dd * 0.99 * ss {
    let mut ksav = replacement
    let mut dtest = ds * ds / ss
    for k in 0..<npt {
      if k != best {
        let mut dstemp = 0.0
        let mut sstemp = 0.0
        for i in 0..<n {
          let diff = points[i][k] - center[i]
          dstemp += d[i] * diff
          sstemp += diff * diff
        }
        if sstemp == 0.0 {
          raise @common.OptimizeError::NumericalFailure(
            "degenerate NEWUOA denominator geometry",
          )
        }
        let candidate = dstemp * dstemp / sstemp
        check_finite([dstemp, sstemp, candidate])
        if candidate < dtest {
          ksav = k
          dtest = candidate
          ds = dstemp
          ss = sstemp
        }
      }
    }
    for i in 0..<n {
      s[i] = points[i][ksav] - center[i]
    }
  }
  let mut ssden = dd * ss - ds * ds
  let mut iterc = 0
  let mut densav = 0.0
  for ;; {
    iterc += 1
    if !ssden.is_finite() || ssden <= 0.0 {
      raise @common.OptimizeError::NumericalFailure(
        "degenerate NEWUOA denominator plane",
      )
    }
    let temp = 1.0 / ssden.sqrt()
    for i in 0..<n {
      s[i] = temp * (dd * s[i] - ds * d[i])
    }
    check_finite(s)
    let coefficients = denominator_coefficients(
      points, center, bmat, zmat, idz, replacement, d, s, dd, alpha,
    )
    let den = coefficients.den
    let denex = coefficients.denex
    let prod = coefficients.prod
    let wvec = coefficients.wvec
    let mut sum = denex[0] + denex[1] + denex[3] + denex[5] + denex[7]
    let denold = sum
    let mut denmax = sum
    let mut isave = 0
    let mut before = 0.0
    let mut after = 0.0
    let angle_step = @math.atan(1.0) * 8.0 / 50.0
    for i in 1..<=49 {
      let par = denominator_angles(i.to_double() * angle_step)
      let sumold = sum
      sum = 0.0
      for j in 0..<9 {
        sum += denex[j] * par[j]
      }
      check_finite([sum])
      if sum.abs() > denmax.abs() {
        denmax = sum
        isave = i
        before = sumold
      } else if i == isave + 1 {
        after = sum
      }
    }
    if isave == 0 {
      before = sum
    }
    if isave == 49 {
      after = denold
    }
    let mut adjustment = 0.0
    if before != after {
      before -= denmax
      after -= denmax
      adjustment = 0.5 * (before - after) / (before + after)
    }
    let angle = angle_step * (isave.to_double() + adjustment)
    check_finite([angle])
    let par = denominator_angles(angle)
    let mut beta = 0.0
    denmax = 0.0
    for j in 0..<9 {
      beta += den[j] * par[j]
      denmax += denex[j] * par[j]
    }
    let vlag = Array::make(ndim, 0.0)
    for k in 0..<ndim {
      for j in 0..<5 {
        vlag[k] += prod[j][k] * par[j]
      }
    }
    let tau = vlag[replacement]
    let w = Array::make(ndim, 0.0)
    dd = 0.0
    let mut tempa = 0.0
    let mut tempb = 0.0
    for i in 0..<n {
      d[i] = par[1] * d[i] + par[2] * s[i]
      w[i] = center[i] + d[i]
      dd += d[i] * d[i]
      tempa += d[i] * w[i]
      tempb += w[i] * w[i]
    }
    check_finite([beta, denmax, tau, dd, tempa, tempb])
    check_finite(d)
    check_finite(vlag)
    let mut finished = iterc >= n
    if !finished {
      if iterc > 1 {
        densav = densav.max(denold)
      }
      if denmax.abs() <= densav.abs() * 1.1 {
        finished = true
      } else {
        densav = denmax
        for i in 0..<n {
          let temp = tempa * center[i] + tempb * d[i] - vlag[npt + i]
          s[i] = tau * bmat[i][replacement] + alpha * temp
        }
        for k in 0..<npt {
          let mut sum = 0.0
          for j in 0..<n {
            sum += points[j][k] * w[j]
          }
          let temp = (tau * hcol[k] - alpha * vlag[k]) * sum
          for i in 0..<n {
            s[i] += temp * points[i][k]
          }
        }
        ss = 0.0
        ds = 0.0
        for i in 0..<n {
          ss += s[i] * s[i]
          ds += d[i] * s[i]
        }
        ssden = dd * ss - ds * ds
        check_finite([ss, ds, ssden])
        if ssden < dd * 1.0e-8 * ss {
          finished = true
        }
      }
    }
    if finished {
      match (lower, upper) {
        (Some(lb), Some(ub)) =>
          for k in 0..<n {
            let low = lb[k] - base[k] - center[k]
            let high = ub[k] - base[k] - center[k]
            if (lb[k].is_finite() && !low.is_finite()) ||
              (ub[k].is_finite() && !high.is_finite()) {
              raise @common.OptimizeError::NumericalFailure(
                "NEWUOA bound overflow",
              )
            }
            if d[k] > high {
              d[k] = high
            } else if d[k] < low {
              d[k] = low
            }
          }
        _ => ()
      }
      for k in 0..<ndim {
        w[k] = 0.0
        for j in 0..<5 {
          w[k] += wvec[j][k] * par[j]
        }
      }
      vlag[best] += 1.0
      check_finite(w)
      check_finite(d)
      check_finite(vlag)
      return { step: d, w, vlag, beta, }
    }
  }
}
