///|
test "NEWUOA subproblem models match pinned C values and gradients" {
  let points = [
    [0.0, 0.4, -0.3, 0.7],
    [0.2, 0.5, 0.0, -0.1],
    [-0.4, 0.1, 0.3, 0.6],
  ]
  let center = [0.25, -0.5, 0.75]
  let step = [-0.1, 0.2, -0.25]
  let quadratic = @nlopt_newuoa.quadratic_model(
    {
      points,
      center,
      gradient: [-1.0, 2.0, -3.0],
      hessian: [2.0, 0.5, 4.0, -0.2, 0.3, 1.5],
      implicit_hessian: [0.2, -0.4, 0.1, 0.3],
    },
    step,
  )
  let expected_quadratic = [-0.8554, 1.00955, -2.26615]
  assert_true((quadratic.value + 1.907125).abs() < 1.0e-12)
  let lagrange = @nlopt_newuoa.lagrange_model(
    points,
    center,
    [0.2, 0.7, -0.5, 0.1],
    [1.0, -2.0, 0.5],
    step,
    false,
  )
  let flipped = @nlopt_newuoa.lagrange_model(
    points,
    center,
    [0.2, 0.7, -0.5, 0.1],
    [1.0, -2.0, 0.5],
    step,
    true,
  )
  let expected_lagrange = [1.035, -2.02875, 0.52835]
  assert_true((lagrange.value - 1.014025).abs() < 1.0e-12)
  assert_eq(flipped.value, -lagrange.value)
  for i in 0..<3 {
    assert_true((quadratic.gradient[i] - expected_quadratic[i]).abs() < 1.0e-12)
    assert_true((lagrange.gradient[i] - expected_lagrange[i]).abs() < 1.0e-12)
    assert_eq(flipped.gradient[i], -lagrange.gradient[i])
  }
  let sphere = @nlopt_newuoa.sphere_constraint(step, 0.6)
  assert_true((sphere.value + 0.2475).abs() < 1.0e-12)
  assert_eq(sphere.gradient, [-0.2, 0.4, -0.5])
}

///|
test "NEWUOA model rejects invalid dimensions and numerical overflow" {
  try
    @nlopt_newuoa.lagrange_model(
      [[0.0], [1.0]],
      [0.0, 0.0],
      [1.0],
      [1.0],
      [0.0, 0.0],
      false,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected model dimension error")
  }
  try
    @nlopt_newuoa.quadratic_model(
      {
        points: [[1.0]],
        center: [0.0],
        gradient: [0.0],
        hessian: [],
        implicit_hessian: [1.0],
      },
      [0.0],
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected packed Hessian dimension error")
  }
  try @nlopt_newuoa.sphere_constraint([0.0], 0.0) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid radius error")
  }
  try @nlopt_newuoa.sphere_constraint([1.0e200], 1.0) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected model overflow error")
  }
}
