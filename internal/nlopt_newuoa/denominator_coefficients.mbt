// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
priv struct DenominatorCoefficients {
  den : Array[Double]
  denex : Array[Double]
  wvec : Array[Array[Double]]
  prod : Array[Array[Double]]
}

///|
fn denominator_coefficients(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  replacement : Int32,
  d : ArrayView[Double],
  s : ArrayView[Double],
  dd : Double,
  alpha : Double,
) -> DenominatorCoefficients raise @common.OptimizeError {
  let n = center.length()
  let npt = points[0].length()
  let ndim = npt + n
  let mut xoptsq = 0.0
  let mut xoptd = 0.0
  let mut xopts = 0.0
  for i in 0..<n {
    xoptsq += center[i] * center[i]
    xoptd += center[i] * d[i]
    xopts += center[i] * s[i]
  }
  let a = 0.5 * xoptd * xoptd
  let b = 0.5 * xopts * xopts
  let den = [
    dd * (xoptsq + 0.5 * dd) + a + b,
    2.0 * xoptd * dd,
    2.0 * xopts * dd,
    a - b,
    xoptd * xopts,
    0.0,
    0.0,
    0.0,
    0.0,
  ]
  let wvec = [ for _ in 0..<5 => Array::make(ndim, 0.0) ]
  let prod = [ for _ in 0..<5 => Array::make(ndim, 0.0) ]
  for k in 0..<npt {
    let mut tempa = 0.0
    let mut tempb = 0.0
    let mut tempc = 0.0
    for i in 0..<n {
      tempa += points[i][k] * d[i]
      tempb += points[i][k] * s[i]
      tempc += points[i][k] * center[i]
    }
    wvec[0][k] = 0.25 * (tempa * tempa + tempb * tempb)
    wvec[1][k] = tempa * tempc
    wvec[2][k] = tempb * tempc
    wvec[3][k] = 0.25 * (tempa * tempa - tempb * tempb)
    wvec[4][k] = 0.5 * tempa * tempb
  }
  for i in 0..<n {
    wvec[1][npt + i] = d[i]
    wvec[2][npt + i] = s[i]
  }
  for jc in 0..<5 {
    let nw = if jc == 1 || jc == 2 { ndim } else { npt }
    for j in 0..<zmat.length() {
      let mut sum = 0.0
      for k in 0..<npt {
        sum += zmat[j][k] * wvec[jc][k]
      }
      if j + 1 < idz {
        sum = -sum
      }
      for k in 0..<npt {
        prod[jc][k] += sum * zmat[j][k]
      }
    }
    if nw == ndim {
      for k in 0..<npt {
        let mut sum = 0.0
        for j in 0..<n {
          sum += bmat[j][k] * wvec[jc][npt + j]
        }
        prod[jc][k] += sum
      }
    }
    for j in 0..<n {
      let mut sum = 0.0
      for i in 0..<nw {
        sum += bmat[j][i] * wvec[jc][i]
      }
      prod[jc][npt + j] = sum
    }
  }
  let par = Array::make(5, 0.0)
  for k in 0..<ndim {
    let mut sum = 0.0
    for i in 0..<5 {
      par[i] = 0.5 * prod[i][k] * wvec[i][k]
      sum += par[i]
    }
    den[0] = den[0] - par[0] - sum
    let a1 = prod[0][k] * wvec[1][k] + prod[1][k] * wvec[0][k]
    let b1 = prod[1][k] * wvec[3][k] + prod[3][k] * wvec[1][k]
    let c1 = prod[2][k] * wvec[4][k] + prod[4][k] * wvec[2][k]
    den[1] = den[1] - a1 - 0.5 * (b1 + c1)
    den[5] -= 0.5 * (b1 - c1)
    let a2 = prod[0][k] * wvec[2][k] + prod[2][k] * wvec[0][k]
    let b2 = prod[1][k] * wvec[4][k] + prod[4][k] * wvec[1][k]
    let c2 = prod[2][k] * wvec[3][k] + prod[3][k] * wvec[2][k]
    den[2] = den[2] - a2 - 0.5 * (b2 - c2)
    den[6] -= 0.5 * (b2 + c2)
    let a3 = prod[0][k] * wvec[3][k] + prod[3][k] * wvec[0][k]
    den[3] = den[3] - a3 - par[1] + par[2]
    let a4 = prod[0][k] * wvec[4][k] + prod[4][k] * wvec[0][k]
    let b4 = prod[1][k] * wvec[2][k] + prod[2][k] * wvec[1][k]
    den[4] = den[4] - a4 - 0.5 * b4
    den[7] = den[7] - par[3] + par[4]
    let a8 = prod[3][k] * wvec[4][k] + prod[4][k] * wvec[3][k]
    den[8] -= 0.5 * a8
  }
  let p = [ for j in 0..<5 => prod[j][replacement] ]
  let mut sum = 0.0
  for i in 0..<5 {
    par[i] = 0.5 * p[i] * p[i]
    sum += par[i]
  }
  let denex = Array::make(9, 0.0)
  denex[0] = alpha * den[0] + par[0] + sum
  denex[1] = alpha * den[1] + 2.0 * p[0] * p[1] + p[1] * p[3] + p[2] * p[4]
  denex[5] = alpha * den[5] + p[1] * p[3] - p[2] * p[4]
  denex[2] = alpha * den[2] + 2.0 * p[0] * p[2] + p[1] * p[4] - p[2] * p[3]
  denex[6] = alpha * den[6] + p[1] * p[4] + p[2] * p[3]
  denex[3] = alpha * den[3] + 2.0 * p[0] * p[3] + par[1] - par[2]
  denex[4] = alpha * den[4] + 2.0 * p[0] * p[4] + p[1] * p[2]
  denex[7] = alpha * den[7] + par[3] - par[4]
  denex[8] = alpha * den[8] + p[3] * p[4]
  check_finite(den)
  check_finite(denex)
  for column in wvec {
    check_finite(column)
  }
  for column in prod {
    check_finite(column)
  }
  { den, denex, wvec, prod, }
}
