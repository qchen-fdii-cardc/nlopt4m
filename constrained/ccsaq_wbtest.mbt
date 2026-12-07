///|
test "CCSAQ dual solves an active convex quadratic constraint" {
  let model : CcsaqModel = {
    gradient: [1.0],
    constraint_values: [0.2],
    constraint_gradients: [[-1.0]],
    lower_step: [-1.0],
    upper_step: [1.0],
    curvature: 2.0,
  }
  let step = ccsaq_subproblem(model, 100.0, 100)
  let expected = (1.0 - 0.2.sqrt()) * 0.5
  assert_true((step[0] - expected).abs() < 1.0e-8)
  assert_true(model.constraint(0, step[:]).abs() < 1.0e-8)
}
