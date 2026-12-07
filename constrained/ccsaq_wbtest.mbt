///|
test "CCSAQ dual solves an active convex quadratic constraint" {
  let model : CcsaqModel = {
    gradient: [1.0],
    constraint_values: [0.2],
    constraint_gradients: [[-1.0]],
    lower_step: [-1.0],
    upper_step: [1.0],
    curvature: 2.0,
    shape: Quadratic,
  }
  let step = ccsaq_subproblem(model, 100.0, 100)
  let expected = (1.0 - 0.2.sqrt()) * 0.5
  assert_true((step[0] - expected).abs() < 1.0e-8)
  assert_true(model.constraint(0, step[:]).abs() < 1.0e-8)
}

///|
test "moving-asymptote model has the requested derivative and dual minimizer" {
  let model : CcsaqModel = {
    gradient: [2.0],
    constraint_values: [],
    constraint_gradients: [],
    lower_step: [-0.5],
    upper_step: [0.5],
    curvature: 1.0,
    shape: MovingAsymptotes([1.0]),
  }
  let h = 1.0e-6
  let difference = (model.term(2.0, 0, h) - model.term(2.0, 0, -h)) / (2.0 * h)
  assert_true((difference - 2.0).abs() < 1.0e-8)
  assert_true(model.term(2.0, 0, 0.25) > 0.5)
  let step = ccsaq_subproblem(model, 10.0, 100)
  let expected = (1.0 - 3.0.sqrt()) / (1.0 + 3.0.sqrt())
  assert_true((step[0] - expected).abs() < 1.0e-12)
}

///|
test "moving-asymptote dual satisfies an active rational constraint" {
  let model : CcsaqModel = {
    gradient: [1.0],
    constraint_values: [0.02],
    constraint_gradients: [[-1.0]],
    lower_step: [-0.5],
    upper_step: [0.5],
    curvature: 1.0,
    shape: MovingAsymptotes([1.0]),
  }
  let step = ccsaq_subproblem(model, 100.0, 100)
  assert_true(step[0] > 0.0)
  assert_true(model.constraint(0, step[:]).abs() < 1.0e-8)
}
