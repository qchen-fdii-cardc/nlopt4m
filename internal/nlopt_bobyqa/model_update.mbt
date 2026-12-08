// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct QuadraticModel {
  interpolation : LagrangeModel
  values : Array[Double]
  gradient : Array[Double]
  hessian : Array[Double]
  implicit_hessian : Array[Double]
}

///|
pub(all) struct QuadraticUpdate {
  model : QuadraticModel
  prediction : Double
  prediction_error : Double
}

///|
/// Update the interpolation matrices and quadratic model after evaluating a
/// trial. The provided Lagrange values must correspond to this exact step.
pub fn update_quadratic_model(
  model : QuadraticModel,
  lagrange : LagrangeValues,
  step : ArrayView[Double],
  trial : ArrayView[Double],
  value : Double,
  replacement : Int32,
  denominator : Double,
) -> QuadraticUpdate raise @common.OptimizeError {
  let state = model.interpolation
  validate_lagrange(state)
  let n = state.point.length()
  let npt = state.points[0].length()
  let wide_n = n.to_int64()
  if model.values.length() != npt ||
    model.gradient.length() != n ||
    model.hessian.length().to_int64() != wide_n * (wide_n + 1L) / 2L ||
    model.implicit_hessian.length() != npt ||
    step.length() != n ||
    trial.length() != n ||
    lagrange.point_products.length() != npt ||
    model.values.any(x => !x.is_finite()) ||
    model.gradient.any(x => !x.is_finite()) ||
    model.hessian.any(x => !x.is_finite()) ||
    model.implicit_hessian.any(x => !x.is_finite()) ||
    step.any(x => !x.is_finite()) ||
    trial.any(x => !x.is_finite()) ||
    lagrange.point_products.any(x => !x.is_finite()) ||
    !value.is_finite() ||
    replacement < 0 ||
    replacement >= npt {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA quadratic update")
  }
  for i in 0..<n {
    if step[i] != trial[i] - state.point[i] {
      raise @common.OptimizeError::InvalidInput(
        "BOBYQA trial and step disagree",
      )
    }
  }
  let mut prediction = 0.0
  let mut ih = 0
  for j in 0..<n {
    prediction += step[j] * model.gradient[j]
    for i in 0..<=j {
      let mut product = step[i] * step[j]
      if i == j {
        product *= 0.5
      }
      prediction += model.hessian[ih] * product
      ih += 1
    }
  }
  for k in 0..<npt {
    let product = lagrange.point_products[k]
    prediction += 0.5 * model.implicit_hessian[k] * (product * product)
  }
  let difference = value - model.values[state.best] - prediction
  check_lagrange_values([prediction, difference])
  let matrices = interpolation_update(
    state.bmat,
    state.zmat,
    lagrange.weights,
    lagrange.beta,
    denominator,
    replacement,
  )
  let hessian = model.hessian.copy()
  let implicit = model.implicit_hessian.copy()
  let points = [ for column in state.points => column.copy() ]
  let values = model.values.copy()
  let gradient = model.gradient.copy()
  let previous_coefficient = implicit[replacement]
  implicit[replacement] = 0.0
  ih = 0
  for i in 0..<n {
    let factor = previous_coefficient * points[i][replacement]
    for j in 0..<=i {
      hessian[ih] += factor * points[j][replacement]
      ih += 1
    }
  }
  for column in matrices.zmat {
    let factor = difference * column[replacement]
    for k in 0..<npt {
      implicit[k] += factor * column[k]
    }
  }
  values[replacement] = value
  let work = Array::make(n, 0.0)
  for i in 0..<n {
    points[i][replacement] = trial[i]
    work[i] = matrices.bmat[i][replacement]
  }
  for k in 0..<npt {
    let mut suma = 0.0
    for column in matrices.zmat {
      suma += column[replacement] * column[k]
    }
    let mut sumb = 0.0
    for j in 0..<n {
      sumb += points[j][k] * state.point[j]
    }
    let factor = suma * sumb
    for i in 0..<n {
      work[i] += factor * points[i][k]
    }
  }
  for i in 0..<n {
    gradient[i] += difference * work[i]
  }
  let improved = value < model.values[state.best]
  let best = if improved { replacement } else { state.best }
  let point = if improved { trial.to_owned() } else { state.point.copy() }
  if improved {
    ih = 0
    for j in 0..<n {
      for i in 0..<=j {
        if i < j {
          gradient[j] += hessian[ih] * step[i]
        }
        gradient[i] += hessian[ih] * step[j]
        ih += 1
      }
    }
    for k in 0..<npt {
      let mut product = 0.0
      for j in 0..<n {
        product += points[j][k] * step[j]
      }
      product *= implicit[k]
      for i in 0..<n {
        gradient[i] += product * points[i][k]
      }
    }
  }
  check_lagrange_values(hessian)
  check_lagrange_values(implicit)
  check_lagrange_values(gradient)
  check_lagrange_values(work)
  {
    model: {
      interpolation: {
        points,
        point,
        bmat: matrices.bmat,
        zmat: matrices.zmat,
        best,
      },
      values,
      gradient,
      hessian,
      implicit_hessian: implicit,
    },
    prediction,
    prediction_error: difference,
  }
}
