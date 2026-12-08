///|
test "BOBYQA base shift preserves the full quadratic Hessian" {
  let state : @nlopt_bobyqa.LagrangeModel = {
    points: [[0.3, 1.0, -1.0]],
    point: [0.3],
    bmat: [[0.0, 0.5, -0.5, 0.2]],
    zmat: [[-2.0, 1.0, 1.0]],
    best: 0,
  }
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: state,
    values: [0.0, 1.0, 1.0],
    gradient: [0.2],
    hessian: [2.0],
    implicit_hessian: [1.0, 2.0, -0.5],
  }
  let shifted = @nlopt_bobyqa.shift_model_base(model, [2.0], [0.4], [-2.0], [
    2.0,
  ])
  let mut old_hessian = model.hessian[0]
  let mut new_hessian = shifted.model.hessian[0]
  for k in 0..<3 {
    let old_point = state.points[0][k]
    let new_point = shifted.model.interpolation.points[0][k]
    old_hessian += model.implicit_hessian[k] * old_point * old_point
    new_hessian += model.implicit_hessian[k] * new_point * new_point
  }
  assert_true((old_hessian - new_hessian).abs() < 1.0e-12)
  assert_true((shifted.base[0] + shifted.trial[0] - 2.4).abs() < 1.0e-12)
  assert_eq(shifted.model.gradient, model.gradient)
}
