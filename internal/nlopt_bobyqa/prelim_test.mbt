///|
test "BOBYQA initial quadratic model matches pinned C" {
  let trace : Array[Array[Double]] = []
  let result = @nlopt_bobyqa.preliminary_model(
    @nlopt_bobyqa.adjust_initial([0.0, 0.0], [-2.0, -2.0], [2.0, 2.0], 0.5),
    [-2.0, -2.0],
    [2.0, 2.0],
    0.5,
    6,
    x => {
      trace.push(x.to_owned())
      (x[0] + 0.3) * (x[0] + 0.3) +
      2.0 * (x[1] - 0.4) * (x[1] - 0.4) +
      x[0] * x[1]
    },
    max_evaluations=20,
  )
  let expected_points = [
    [0.0, -0.5, 0.0, 0.5, 0.0, -0.5],
    [0.0, 0.0, 0.5, 0.0, -0.5, 0.5],
  ]
  let expected_values = [0.41, 0.36, 0.11, 0.96, 1.71, -0.19]
  let expected_gradient = [0.6, -1.6]
  let expected_hessian = [2.0, 1.0, 4.0]
  let expected_bmat = [
    [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
  ]
  let expected_zmat = [
    [-5.6568542494923806, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0, 0.0],
    [-5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0],
    [4.0, -4.0, -4.0, 0.0, 0.0, 4.0],
  ]
  assert_eq(result.evaluations, 6)
  assert_eq(result.best, 5)
  assert_eq(result.stop, Initialized)
  for j in 0..<2 {
    for k in 0..<6 {
      assert_true((result.points[j][k] - expected_points[j][k]).abs() < 1.0e-12)
    }
    for k in 0..<8 {
      assert_true((result.bmat[j][k] - expected_bmat[j][k]).abs() < 1.0e-12)
    }
    assert_true((result.gradient[j] - expected_gradient[j]).abs() < 1.0e-12)
  }
  for j in 0..<3 {
    assert_true((result.hessian[j] - expected_hessian[j]).abs() < 1.0e-12)
    for k in 0..<6 {
      assert_true((result.zmat[j][k] - expected_zmat[j][k]).abs() < 1.0e-12)
    }
  }
  for k in 0..<6 {
    assert_true((result.values[k] - expected_values[k]).abs() < 1.0e-12)
    assert_eq(result.implicit_hessian[k], 0.0)
  }
  assert_eq(trace[1], [0.5, 0.0])
  assert_eq(trace[3], [-0.5, 0.0])
  assert_eq(trace[5], [-0.5, 0.5])
}

///|
test "BOBYQA initialization stops at the evaluation limit" {
  let result = @nlopt_bobyqa.preliminary_model(
    @nlopt_bobyqa.adjust_initial([0.0, 0.0], [-2.0, -2.0], [2.0, 2.0], 0.5),
    [-2.0, -2.0],
    [2.0, 2.0],
    0.5,
    5,
    x => x[0] * x[0] + x[1] * x[1],
    max_evaluations=2,
  )
  assert_eq(result.evaluations, 2)
  assert_eq(result.best, 0)
  assert_eq(result.stop, EvaluationLimit)
}

///|
test "BOBYQA boundary initialization matches pinned C" {
  let result = @nlopt_bobyqa.preliminary_model(
    @nlopt_bobyqa.adjust_initial([0.0, 2.0], [0.0, -2.0], [2.0, 2.0], 0.5),
    [0.0, -2.0],
    [2.0, 2.0],
    0.5,
    5,
    x => {
      (x[0] + 0.3) * (x[0] + 0.3) +
      2.0 * (x[1] - 0.4) * (x[1] - 0.4) +
      x[0] * x[1]
    },
    max_evaluations=20,
  )
  let points = [[0.0, 0.5, 0.0, 1.0, 0.0], [0.0, 0.0, -0.5, 0.0, -1.0]]
  let values = [5.21, 6.76, 2.51, 8.81, 0.81]
  assert_eq(result.evaluations, 5)
  assert_eq(result.best, 4)
  assert_eq(result.stop, Initialized)
  for j in 0..<2 {
    for k in 0..<5 {
      assert_eq(result.points[j][k], points[j][k])
    }
  }
  for k in 0..<5 {
    assert_true((result.values[k] - values[k]).abs() < 1.0e-12)
  }
  assert_true((result.gradient[0] - 2.6).abs() < 1.0e-12)
  assert_true((result.gradient[1] - 6.4).abs() < 1.0e-12)
  assert_true((result.hessian[0] - 2.0).abs() < 1.0e-12)
  assert_true((result.hessian[2] - 4.0).abs() < 1.0e-12)
}

///|
test "BOBYQA initialization prioritizes target over evaluation budget" {
  let result = @nlopt_bobyqa.preliminary_model(
    @nlopt_bobyqa.adjust_initial([0.0], [-1.0], [1.0], 0.5),
    [-1.0],
    [1.0],
    0.5,
    3,
    x => x[0] * x[0],
    max_evaluations=1,
    stop_value=1.0,
  )
  assert_eq(result.evaluations, 1)
  assert_eq(result.stop, StopValue)
}

///|
test "BOBYQA initialization constructs three-dimensional cross terms" {
  let result = @nlopt_bobyqa.preliminary_model(
    @nlopt_bobyqa.adjust_initial(
      [0.0, 0.0, 0.0],
      [-2.0, -2.0, -2.0],
      [2.0, 2.0, 2.0],
      0.5,
    ),
    [-2.0, -2.0, -2.0],
    [2.0, 2.0, 2.0],
    0.5,
    10,
    x => {
      x[0] * x[0] +
      2.0 * x[1] * x[1] +
      3.0 * x[2] * x[2] +
      x[0] * x[1] +
      0.5 * x[0] * x[2] -
      x[1] * x[2]
    },
    max_evaluations=20,
  )
  let expected = [2.0, 1.0, 4.0, 0.5, -1.0, 6.0]
  assert_eq(result.evaluations, 10)
  assert_eq(result.best, 0)
  assert_eq(result.stop, Initialized)
  for i in 0..<expected.length() {
    assert_true((result.hessian[i] - expected[i]).abs() < 1.0e-12)
  }
}

///|
test "BOBYQA initialization rejects an unadjusted base" {
  try
    @nlopt_bobyqa.preliminary_model(
      { point: [0.1], lower_displacement: [-0.1], upper_displacement: [1.9], },
      [0.0],
      [2.0],
      0.5,
      3,
      x => x[0] * x[0],
      max_evaluations=3,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unadjusted base error")
  }
}
