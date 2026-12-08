// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct LagrangeModel {
  points : Array[Array[Double]]
  point : Array[Double]
  bmat : Array[Array[Double]]
  zmat : Array[Array[Double]]
  best : Int32
}

///|
pub(all) struct LagrangeValues {
  weights : Array[Double]
  point_products : Array[Double]
  beta : Double
  squared_length : Double
}

///|
fn check_lagrange_values(
  values : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  if values.any(x => !x.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA interpolation arithmetic overflow",
    )
  }
}

///|
fn validate_lagrange(model : LagrangeModel) -> Unit raise @common.OptimizeError {
  let n = model.point.length()
  let npt = if model.points.length() == 0 {
    0
  } else {
    model.points[0].length()
  }
  if n == 0 ||
    model.points.length() != n ||
    model.bmat.length() != n ||
    npt <= n + 1 ||
    model.zmat.length() != npt - n - 1 ||
    model.best < 0 ||
    model.best >= npt ||
    model.point.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA Lagrange model")
  }
  for i in 0..<n {
    if model.points[i].length() != npt ||
      model.points[i].any(x => !x.is_finite()) ||
      model.bmat[i].length() != npt + n ||
      model.bmat[i].any(x => !x.is_finite()) ||
      model.point[i] != model.points[i][model.best] {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA Lagrange model")
    }
  }
  for column in model.zmat {
    if column.length() != npt || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid BOBYQA ZMAT")
    }
  }
}

///|
/// Compute the Lagrange weights and update scalar for a trial displacement.
pub fn lagrange_values(
  model : LagrangeModel,
  step : ArrayView[Double],
) -> LagrangeValues raise @common.OptimizeError {
  validate_lagrange(model)
  let n = model.point.length()
  let npt = model.points[0].length()
  if step.length() != n || step.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA trial step")
  }
  let products = Array::make(npt, 0.0)
  let work = Array::make(npt, 0.0)
  let weights = Array::make(npt + n, 0.0)
  for k in 0..<npt {
    let mut suma = 0.0
    let mut sumb = 0.0
    let mut sum = 0.0
    for j in 0..<n {
      suma += model.points[j][k] * step[j]
      sumb += model.points[j][k] * model.point[j]
      sum += model.bmat[j][k] * step[j]
    }
    work[k] = suma * (0.5 * suma + sumb)
    weights[k] = sum
    products[k] = suma
  }
  check_lagrange_values(work)
  check_lagrange_values(weights)
  check_lagrange_values(products)
  let mut beta = 0.0
  for column in model.zmat {
    let mut sum = 0.0
    for k in 0..<npt {
      sum += column[k] * work[k]
    }
    beta -= sum * sum
    for k in 0..<npt {
      weights[k] += sum * column[k]
    }
  }
  let mut dsq = 0.0
  let mut bsum = 0.0
  let mut dx = 0.0
  let mut xoptsq = 0.0
  for j in 0..<n {
    dsq += step[j] * step[j]
    xoptsq += model.point[j] * model.point[j]
    let mut sum = 0.0
    for k in 0..<npt {
      sum += work[k] * model.bmat[j][k]
    }
    bsum += sum * step[j]
    for i in 0..<n {
      sum += model.bmat[i][npt + j] * step[i]
    }
    weights[npt + j] = sum
    bsum += sum * step[j]
    dx += step[j] * model.point[j]
  }
  beta = dx * dx + dsq * (xoptsq + dx + dx + 0.5 * dsq) + beta - bsum
  weights[model.best] += 1.0
  check_lagrange_values(weights)
  check_lagrange_values([beta, dsq])
  { weights, point_products: products, beta, squared_length: dsq, }
}
