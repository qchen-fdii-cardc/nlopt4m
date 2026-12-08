///|
fn check_rescue_result(
  limit : Int32,
  target : Double?,
  expected_stop : @nlopt_bobyqa.RescueStop?,
) -> Unit raise {
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: {
      points: [[0.0, 0.0, 0.0, 0.5, 0.0, -0.5], [0.0, 0.0, 0.5, 0.0, -0.5, 0.5]],
      point: [-0.5, 0.5],
      bmat: [Array::make(8, 0.0), Array::make(8, 0.0)],
      zmat: [Array::make(6, 0.0), Array::make(6, 0.0), Array::make(6, 0.0)],
      best: 5,
    },
    values: [0.41, 0.41, 0.11, 0.96, 1.71, -0.19],
    gradient: [0.1, -0.1],
    hessian: [2.0, 1.0, 4.0],
    implicit_hessian: [0.2, -0.1, 0.3, 0.0, -0.4, 0.05],
  }
  let samples : Array[Array[Double]] = []
  let result = @nlopt_bobyqa.rescue_model(
    model,
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    0.3,
    x => {
      samples.push(x.to_owned())
      x[0] * x[0] + x[1] * x[1] - 1.0
    },
    6,
    limit,
    target,
  )
  assert_eq(result.stop, expected_stop)
  assert_eq(result.evaluations, 7)
  assert_eq(samples, [[-0.5, 0.2]])
  assert_eq(result.base, [-0.5, 0.5])
  assert_eq(result.model.interpolation.best, 1)
  assert_eq(result.model.interpolation.point, [0.0, -0.3])
  assert_true((result.model.values[1] + 0.71).abs() < 1.0e-12)
  let expected_gradient = if expected_stop is None {
    [1.3157291666666679, 2.331458333333333]
  } else {
    [0.1, -0.1]
  }
  let expected_hessian = if expected_stop is None {
    [1.9875, 0.8375, -0.039125000000006516]
  } else {
    [1.9875, 0.8375, 4.3375]
  }
  let expected_implicit = if expected_stop is None {
    [
      50.774333333333452, 0.0, -24.987166666666724, -9.7258333333333571, -6.2355000000000231,
      38.953333333333426,
    ]
  } else {
    [0.2, 0.0, 0.3, 0.0, -0.4, 0.05]
  }
  for i in 0..<2 {
    assert_true(
      (result.model.gradient[i] - expected_gradient[i]).abs() < 1.0e-10,
    )
  }
  for i in 0..<3 {
    assert_true((result.model.hessian[i] - expected_hessian[i]).abs() < 1.0e-10)
  }
  for i in 0..<6 {
    assert_true(
      (result.model.implicit_hessian[i] - expected_implicit[i]).abs() < 1.0e-10,
    )
  }
  assert_eq(model.interpolation.point, [-0.5, 0.5])
  assert_eq(model.hessian, [2.0, 1.0, 4.0])
}

///|
test "BOBYQA rescue completion and stops match pinned C" {
  check_rescue_result(100, None, None)
  check_rescue_result(7, None, Some(EvaluationLimit))
  check_rescue_result(100, Some(-0.5), Some(StopValue))
}

///|
test "BOBYQA rescue replaces several duplicate points" {
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: {
      points: [Array::make(6, -0.5), Array::make(6, 0.5)],
      point: [-0.5, 0.5],
      bmat: [Array::make(8, 0.0), Array::make(8, 0.0)],
      zmat: [Array::make(6, 0.0), Array::make(6, 0.0), Array::make(6, 0.0)],
      best: 5,
    },
    values: Array::make(6, -0.19),
    gradient: [0.1, -0.1],
    hessian: [2.0, 1.0, 4.0],
    implicit_hessian: [0.2, -0.1, 0.3, 0.0, -0.4, 0.05],
  }
  let samples : Array[Array[Double]] = []
  let result = @nlopt_bobyqa.rescue_model(
    model,
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    0.3,
    x => {
      samples.push(x.to_owned())
      x[0] * x[0] + x[1] * x[1] - 1.0
    },
    6,
    100,
    None,
  )
  let expected_samples = [
    [-0.2, 0.8],
    [-0.2, 0.5],
    [-0.5, 0.8],
    [-0.8, 0.5],
    [-0.5, 0.2],
  ]
  assert_eq(result.stop, None)
  assert_eq(result.evaluations, 11)
  assert_eq(result.model.interpolation.best, 1)
  for k in 0..<5 {
    for i in 0..<2 {
      assert_true((samples[k][i] - expected_samples[k][i]).abs() < 1.0e-12)
    }
  }
  let expected_gradient = [-1.0, 1.0000000000000002]
  let expected_hessian = [
    -12.114236111111106, -4.4569444444444413, -8.7315972222222165,
  ]
  let expected_implicit = [
    87.793209876543159, -7.5115740740740486, -45.096450617283949, 0.0, 0.0, 202.93580246913575,
  ]
  for i in 0..<2 {
    assert_true(
      (result.model.gradient[i] - expected_gradient[i]).abs() < 1.0e-10,
    )
  }
  for i in 0..<3 {
    assert_true((result.model.hessian[i] - expected_hessian[i]).abs() < 1.0e-10)
  }
  for i in 0..<6 {
    assert_true(
      (result.model.implicit_hessian[i] - expected_implicit[i]).abs() < 1.0e-10,
    )
  }
}
