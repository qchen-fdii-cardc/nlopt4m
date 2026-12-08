// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct LeastNormUpdate {
  model : QuadraticModel
  rejected_count : Int32
  replaced : Bool
}

///|
/// Apply NEWUOA's least-Frobenius-norm interpolation safeguard.
pub fn least_norm_update(
  model : QuadraticModel,
  values : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  best : Int32,
  rejected_count : Int32,
  trust_step : Bool,
  delta : Double,
  rho : Double,
  ratio : Double,
) -> LeastNormUpdate raise @common.OptimizeError {
  let npt = validate_interpolation_geometry(
    model.points,
    model.center,
    bmat,
    zmat,
    idz,
  )
  validate_quadratic(model, model.center)
  let n = model.center.length()
  if values.length() != npt ||
    values.any(value => !value.is_finite()) ||
    best < 0 ||
    best >= npt ||
    rejected_count < 0 ||
    rejected_count > 2 ||
    !delta.is_finite() ||
    !rho.is_finite() ||
    delta <= 0.0 ||
    rho <= 0.0 ||
    !ratio.is_finite() {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA least-norm input")
  }
  if !trust_step || delta != rho {
    return { model, rejected_count, replaced: false, }
  }
  if ratio.abs() > 0.01 {
    return { model, rejected_count: 0, replaced: false, }
  }
  let differences = [ for k in 0..<npt => values[k] - values[best] ]
  let interpolant = Array::make(n, 0.0)
  let mut model_norm = 0.0
  let mut interpolant_norm = 0.0
  for i in 0..<n {
    let mut sum = 0.0
    for k in 0..<npt {
      sum += bmat[i][k] * differences[k]
    }
    interpolant[i] = sum
    interpolant_norm += sum * sum
    model_norm += model.gradient[i] * model.gradient[i]
  }
  check_finite(differences)
  check_finite(interpolant)
  check_finite([model_norm, interpolant_norm, 100.0 * interpolant_norm])
  let next_count = if model_norm < 100.0 * interpolant_norm {
    0
  } else {
    rejected_count + 1
  }
  if next_count < 3 {
    return { model, rejected_count: next_count, replaced: false, }
  }
  let projected = Array::make(zmat.length(), 0.0)
  for j in 0..<zmat.length() {
    for k in 0..<npt {
      projected[j] += differences[k] * zmat[j][k]
    }
    if j + 1 < idz {
      projected[j] = -projected[j]
    }
  }
  let implicit_hessian = Array::make(npt, 0.0)
  for k in 0..<npt {
    for j in 0..<zmat.length() {
      implicit_hessian[k] += zmat[j][k] * projected[j]
    }
  }
  check_finite(projected)
  check_finite(implicit_hessian)
  {
    model: {
      ..model,
      gradient: interpolant,
      hessian: Array::make(model.hessian.length(), 0.0),
      implicit_hessian,
    },
    rejected_count: 0,
    replaced: true,
  }
}
