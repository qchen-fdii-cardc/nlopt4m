// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct ModelUpdate {
  points : Array[Array[Double]]
  values : Array[Double]
  gradient : Array[Double]
  hessian : Array[Double]
  implicit_hessian : Array[Double]
}

///|
/// Update the quadratic model after its interpolation matrices are updated.
pub fn replace_model_point(
  model : QuadraticModel,
  values : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  replacement : Int32,
  new_point : ArrayView[Double],
  new_value : Double,
  difference : Double,
) -> ModelUpdate raise @common.OptimizeError {
  let npt = validate_interpolation_geometry(
    model.points,
    model.center,
    bmat,
    zmat,
    idz,
  )
  let n = model.center.length()
  validate_quadratic(model, new_point)
  if values.length() != npt ||
    values.any(value => !value.is_finite()) ||
    replacement < 0 ||
    replacement >= npt ||
    !new_value.is_finite() ||
    !difference.is_finite() {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA model update")
  }
  let points = [ for column in model.points => column.copy() ]
  let next_values = values.to_owned()
  let gradient = model.gradient.copy()
  let hessian = model.hessian.copy()
  let implicit_hessian = model.implicit_hessian.copy()
  next_values[replacement] = new_value
  let mut ih = 0
  for i in 0..<n {
    let temp = implicit_hessian[replacement] * points[i][replacement]
    for j in 0..<=i {
      hessian[ih] += temp * points[j][replacement]
      ih += 1
    }
  }
  implicit_hessian[replacement] = 0.0
  for j in 0..<zmat.length() {
    let mut temp = difference * zmat[j][replacement]
    if j + 1 < idz {
      temp = -temp
    }
    for k in 0..<npt {
      implicit_hessian[k] += temp * zmat[j][k]
    }
  }
  for i in 0..<n {
    gradient[i] += difference * bmat[i][replacement]
    points[i][replacement] = new_point[i]
  }
  check_finite(gradient)
  check_finite(hessian)
  check_finite(implicit_hessian)
  { points, values: next_values, gradient, hessian, implicit_hessian, }
}
