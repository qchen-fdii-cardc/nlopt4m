///|
fn check_model_update_values(
  actual : ArrayView[Double],
  expected : ArrayView[Double],
) -> Unit raise {
  assert_eq(actual.length(), expected.length())
  for i in 0..<actual.length() {
    if !actual[i].is_finite() || (actual[i] - expected[i]).abs() > 1.0e-9 {
      fail("model update output \{i}: \{actual[i]} != \{expected[i]}")
    }
  }
}

///|
test "BOBYQA quadratic model updates match nonlinear pinned C iterations" {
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
  let original : @nlopt_bobyqa.QuadraticModel = {
    interpolation: state,
    values: [
      0.41000000000000003, 0.37875000000000009, 0.13499999999999998, 0.97875000000000023,
      1.6850000000000003, -0.14624999999999999,
    ],
    gradient: [0.024999999999999578, -0.049999999999999378],
    hessian: [2.1500000000000012, 1.0000000000000002, 4.0000000000000018],
    implicit_hessian: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  }
  let first_trial = [-0.51973684210526283, 0.51743421052631555]
  let first_step = [
    first_trial[0] - state.point[0],
    first_trial[1] - state.point[1],
  ]
  let first_lagrange = @nlopt_bobyqa.lagrange_values(state, first_step)
  let first = @nlopt_bobyqa.update_quadratic_model(
    original, first_lagrange, first_step, first_trial, -0.14346589910569688, 0, 0.0057365019672651011,
  )
  assert_true((first.prediction + 0.0006825657894736646).abs() < 1.0e-13)
  assert_true((first.prediction_error - 0.0034666666837767802).abs() < 1.0e-13)
  assert_eq(first.model.interpolation.best, 5)
  assert_eq(first.model.interpolation.point, [-0.5, 0.5])
  check_model_update_values(first.model.gradient, [
    -0.066541602114397747, 0.041541602114397946,
  ])
  check_model_update_values(first.model.implicit_hessian, [
    48.345374286407193, 2.2250841334702263, 2.5673247710833236, -0.25951740000643386,
    -0.13991993344915044, -52.738345857505159,
  ])
  check_model_update_values(first.model.interpolation.zmat[0], [
    118.09225620388912, 5.4351674683146216, 6.2711516686014246, -0.63391784101966686,
    -0.34177955746127986, -128.82287794232423,
  ])
  assert_eq(original.interpolation.points[0][0], 0.0)
  assert_eq(original.implicit_hessian[0], 0.0)
  let unchanged = @nlopt_bobyqa.least_norm_update(
    first.model,
    [-2.0, -2.0],
    [2.0, 2.0],
    0,
  )
  assert_false(unchanged.replaced)
  assert_eq(unchanged.rejected_count, 0)
  assert_true(
    (unchanged.gradient_norm_squared - 0.0061534895181817742).abs() < 1.0e-12,
  )
  assert_true(
    (unchanged.interpolant_norm_squared - 0.006153489518182587).abs() < 1.0e-12,
  )
  let poor_model : @nlopt_bobyqa.QuadraticModel = {
    ..first.model,
    gradient: [10.0, 10.0],
  }
  let replacement = @nlopt_bobyqa.least_norm_update(
    poor_model,
    [-2.0, -2.0],
    [2.0, 2.0],
    2,
  )
  assert_true(replacement.replaced)
  assert_eq(replacement.rejected_count, 0)
  check_model_update_values(replacement.model.gradient, [
    -0.066541602114398302, 0.041541602114406828,
  ])
  check_model_update_values(replacement.model.hessian, [0.0, 0.0, 0.0])
  check_model_update_values(replacement.model.implicit_hessian, [
    425.95448114455797, 16.464451750863333, 23.179816413415072, -3.7065186400843628,
    1.04721354351225, -462.93944421226428,
  ])
  let first_rejection = @nlopt_bobyqa.least_norm_update(
    poor_model,
    [-2.0, -2.0],
    [2.0, 2.0],
    0,
  )
  assert_false(first_rejection.replaced)
  assert_eq(first_rejection.rejected_count, 1)
  let bound_model : @nlopt_bobyqa.QuadraticModel = {
    ..first.model,
    gradient: [10.0, -10.0],
  }
  let projected = @nlopt_bobyqa.least_norm_update(
    bound_model,
    [-0.5, -2.0],
    [2.0, 0.5],
    2,
  )
  assert_eq(projected.gradient_norm_squared, 0.0)
  assert_true(projected.interpolant_norm_squared > 0.0)
  assert_eq(projected.rejected_count, 0)
  assert_false(projected.replaced)
  let second_trial = [-0.46770907998304317, 0.53817455283901172]
  let second_step = [
    second_trial[0] - first.model.interpolation.point[0],
    second_trial[1] - first.model.interpolation.point[1],
  ]
  let second_lagrange = @nlopt_bobyqa.lagrange_values(
    first.model.interpolation,
    second_step,
  )
  let second = @nlopt_bobyqa.update_quadratic_model(
    first.model,
    second_lagrange,
    second_step,
    second_trial,
    -0.13986817433067694,
    3,
    0.0014015529328559862,
  )
  assert_true((second.prediction - 0.0053887263216313794).abs() < 1.0e-12)
  assert_true(
    (second.prediction_error - 0.00099309934769166962).abs() < 1.0e-12,
  )
  assert_eq(second.model.interpolation.best, 5)
  check_model_update_values(second.model.gradient, [
    -0.054385565691766259, 0.055912553901618436,
  ])
  check_model_update_values(second.model.hessian, [
    2.0851206499983928, 1.0000000000000002, 4.0000000000000018,
  ])
  check_model_update_values(second.model.implicit_hessian, [
    49.031943234671552, 2.6281757234715877, 2.4052544704784435, 3.685879810335603,
    -0.18878912728705616, -57.302946711663701,
  ])
  check_model_update_values(second.model.interpolation.bmat[0], [
    9.4156631580296626, -3.5664087967683908, 3.1690701065496167, -26.711313698383329,
    0.92766659594780576, 16.765322634624635, 0.0, 0.0,
  ])
}
