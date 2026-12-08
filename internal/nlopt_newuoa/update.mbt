// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct InterpolationUpdate {
  bmat : Array[Array[Double]]
  zmat : Array[Array[Double]]
  vlag : Array[Double]
  idz : Int32
}

///|
/// Update NEWUOA's column-major interpolation matrices. `replacement` is
/// zero-based; `idz` retains the one-based sign partition used by NLopt.
pub fn interpolation_update(
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  vlag : ArrayView[Double],
  beta : Double,
  replacement : Int32,
  idz : Int32,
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
    idz < 1 ||
    idz > nptm + 1 ||
    !beta.is_finite() ||
    vlag.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid NEWUOA interpolation update",
    )
  }
  for column in bmat {
    if column.length() != ndim || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid NEWUOA BMAT")
    }
  }
  for column in zmat {
    if column.length() != npt || column.any(value => !value.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid NEWUOA ZMAT")
    }
  }
  let b = [ for column in bmat => column.copy() ]
  let z = [ for column in zmat => column.copy() ]
  let v = vlag.to_owned()
  let work = Array::make(ndim, 0.0)
  let mut jl = 0
  for j in 1..<nptm {
    if j + 1 == idz {
      jl = j
    } else if z[j][replacement] != 0.0 {
      let a = z[jl][replacement]
      let c = z[j][replacement]
      let norm = (a * a + c * c).sqrt()
      if !norm.is_finite() || norm == 0.0 {
        raise @common.OptimizeError::NumericalFailure(
          "NEWUOA interpolation rotation failed",
        )
      }
      let ca = a / norm
      let cb = c / norm
      for i in 0..<npt {
        let next = ca * z[jl][i] + cb * z[j][i]
        z[j][i] = ca * z[j][i] - cb * z[jl][i]
        z[jl][i] = next
      }
      z[j][replacement] = 0.0
    }
  }
  let mut a = z[0][replacement]
  if idz >= 2 {
    a = -a
  }
  let mut c = 0.0
  if jl > 0 {
    c = z[jl][replacement]
  }
  for i in 0..<npt {
    work[i] = a * z[0][i]
    if jl > 0 {
      work[i] += c * z[jl][i]
    }
  }
  let alpha = work[replacement]
  let tau = v[replacement]
  let tausq = tau * tau
  let denom = alpha * beta + tausq
  if !denom.is_finite() || denom == 0.0 {
    raise @common.OptimizeError::NumericalFailure(
      "NEWUOA interpolation denominator failed",
    )
  }
  v[replacement] -= 1.0
  let mut next_idz = idz
  let mut exchange = false
  if jl == 0 {
    let root = denom.abs().sqrt()
    let tempb = a / root
    let tempa = tau / root
    for i in 0..<npt {
      z[0][i] = tempa * z[0][i] - tempb * v[i]
    }
    // The pinned implementation tests the nonnegative square root, not denom.
    if idz >= 2 {
      exchange = true
    }
  } else {
    let ja = if beta >= 0.0 { jl } else { 0 }
    let jb = jl - ja
    let temp = z[jb][replacement] / denom
    let tempa = temp * beta
    let tempb = temp * tau
    let zja = z[ja][replacement]
    let scale_denominator = beta.abs() * zja * zja + tausq
    if !scale_denominator.is_finite() || scale_denominator <= 0.0 {
      raise @common.OptimizeError::NumericalFailure(
        "NEWUOA interpolation scaling failed",
      )
    }
    let scala = 1.0 / scale_denominator.sqrt()
    let scalb = scala * denom.abs().sqrt()
    for i in 0..<npt {
      z[ja][i] = scala * (tau * z[ja][i] - zja * v[i])
      z[jb][i] = scalb * (z[jb][i] - tempa * work[i] - tempb * v[i])
    }
    if denom <= 0.0 {
      if beta < 0.0 {
        next_idz += 1
      } else {
        exchange = true
      }
    }
  }
  if exchange {
    next_idz -= 1
    for i in 0..<npt {
      let temp = z[0][i]
      z[0][i] = z[next_idz - 1][i]
      z[next_idz - 1][i] = temp
    }
  }
  for j in 0..<n {
    let jp = npt + j
    work[jp] = b[j][replacement]
    let tempa = (alpha * v[jp] - tau * work[jp]) / denom
    let tempb = (-beta * work[jp] - tau * v[jp]) / denom
    for i in 0..<=jp {
      b[j][i] += tempa * v[i] + tempb * work[i]
      if i >= npt {
        b[i - npt][jp] = b[j][i]
      }
    }
  }
  if b.any(column => column.any(value => !value.is_finite())) ||
    z.any(column => column.any(value => !value.is_finite())) ||
    v.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "NEWUOA interpolation update overflow",
    )
  }
  { bmat: b, zmat: z, vlag: v, idz: next_idz, }
}
