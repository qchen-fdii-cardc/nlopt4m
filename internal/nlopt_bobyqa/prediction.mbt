// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
fn model_prediction(
  model : QuadraticModel,
  lagrange : LagrangeValues,
  step : ArrayView[Double],
) -> Double raise @common.OptimizeError {
  let mut prediction = 0.0
  let mut ih = 0
  for j in 0..<step.length() {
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
  for k in 0..<model.implicit_hessian.length() {
    let product = lagrange.point_products[k]
    prediction += 0.5 * model.implicit_hessian[k] * (product * product)
  }
  check_lagrange_values([prediction])
  prediction
}
