// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct InterpolationUpdate {
  bmat : Array[Array[Double]]
  zmat : Array[Array[Double]]
  vlag : Array[Double]
}

///|
/// Update the interpolation matrices, using column-major arrays and a
/// zero-based replacement point index.
pub fn interpolation_update(
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  vlag : ArrayView[Double],
  beta : Double,
  denominator : Double,
  replacement : Int32,
) -> InterpolationUpdate raise @common.OptimizeError {
  let n = bmat.length()
  let ndim = vlag.length()
  let npt = ndim - n
  let nptm = npt - n - 1
  if n == 0 ||
    nptm <= 0 ||
    zmat.length() != nptm ||
    replacement < 0 ||
    replacement >= npt ||
    !beta.is_finite() ||
    !denominator.is_finite() ||
    denominator <= 0.0 ||
    vlag.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA interpolation update",
    )
  }
  for column in bmat {
    if column.length() != ndim || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA BMAT")
    }
  }
  for column in zmat {
    if column.length() != npt || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA ZMAT")
    }
  }
  let b = [ for column in bmat => column.copy() ]
  let z = [ for column in zmat => column.copy() ]
  let v = vlag.to_owned()
  let work = Array::make(ndim, 0.0)
  let mut ztest = 0.0
  for column in z {
    for entry in column {
      ztest = ztest.max(entry.abs())
    }
  }
  ztest *= 1.0e-20
  for j in 1..<nptm {
    if z[j][replacement].abs() > ztest {
      let a = z[0][replacement]
      let c = z[j][replacement]
      let norm = (a * a + c * c).sqrt()
      if !norm.is_finite() || norm == 0.0 {
        raise @common.OptimizeError::NumericalFailure(
          "BOBYQA interpolation rotation overflow",
        )
      }
      let ca = a / norm
      let cb = c / norm
      for i in 0..<npt {
        let next = ca * z[0][i] + cb * z[j][i]
        z[j][i] = ca * z[j][i] - cb * z[0][i]
        z[0][i] = next
      }
    }
    z[j][replacement] = 0.0
  }
  for i in 0..<npt {
    work[i] = z[0][replacement] * z[0][i]
  }
  let alpha = work[replacement]
  let tau = v[replacement]
  v[replacement] -= 1.0
  let root = denominator.sqrt()
  let tempb = z[0][replacement] / root
  let tempa = tau / root
  for i in 0..<npt {
    z[0][i] = tempa * z[0][i] - tempb * v[i]
  }
  for j in 0..<n {
    let jp = npt + j
    work[jp] = b[j][replacement]
    let a = (alpha * v[jp] - tau * work[jp]) / denominator
    let c = (-beta * work[jp] - tau * v[jp]) / denominator
    for i in 0..<=jp {
      b[j][i] += a * v[i] + c * work[i]
      if i >= npt {
        b[i - npt][jp] = b[j][i]
      }
    }
  }
  if b.any(column => column.any(value => !value.is_finite())) ||
    z.any(column => column.any(value => !value.is_finite())) ||
    v.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA interpolation update overflow",
    )
  }
  { bmat: b, zmat: z, vlag: v, }
}
