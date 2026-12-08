///|
test "BOBYQA model gradient moves to an improving pinned C trial" {
  let state : @nlopt_bobyqa.LagrangeModel = {
    points: [[0.0, -0.5, 0.0, 0.5, 0.0, -0.5], [0.0, 0.0, 0.5, 0.0, -0.5, 0.5]],
    point: [-0.5, 0.5],
    bmat: [
      [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
    ],
    zmat: [
      [
        -5.6568542494923806, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0, 0.0,
      ],
      [
        -5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0,
      ],
      [4.0, -4.0, -4.0, 0.0, 0.0, 4.0],
    ],
    best: 5,
  }
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: state,
    values: [
      0.41000000000000003, 0.3600000000000001, 0.10999999999999999, 0.96000000000000019,
      1.7100000000000002, -0.19,
    ],
    gradient: [0.099999999999999756, -0.10000000000000009],
    hessian: [2.0000000000000009, 1.0000000000000002, 4.0000000000000009],
    implicit_hessian: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  }
  let trial = [-0.57142857142857129, 0.54285714285714282]
  let step = [trial[0] - state.point[0], trial[1] - state.point[1]]
  let terms = @nlopt_bobyqa.lagrange_values(state, step)
  let result = @nlopt_bobyqa.update_quadratic_model(
    model, terms, step, trial, -0.19571428571428573, 0, 0.059575843398583891,
  )
  assert_eq(result.model.interpolation.best, 0)
  assert_eq(result.model.interpolation.point, trial)
  assert_eq(result.model.interpolation.points[0][0], trial[0])
  assert_eq(result.model.interpolation.points[1][0], trial[1])
  assert_eq(result.model.values[0], -0.19571428571428573)
  assert_true((result.prediction + 0.0057142857142856978).abs() < 1.0e-13)
  assert_true(result.model.gradient[0].abs() < 1.0e-12)
  assert_true(result.model.gradient[1].abs() < 1.0e-12)
}
