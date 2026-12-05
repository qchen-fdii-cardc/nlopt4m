///|
test "equality constrained quadratic solves KKT equations" {
  let result = @nlopt4m.equality_constrained_quadratic(
    [[1.0, 0.0], [0.0, 1.0]],
    [-2.0, -4.0],
    [[1.0, 1.0]],
    [3.0],
  )
  assert_true(result.solution.termination is KktTolerance)
  assert_true((result.solution.x[0] - 0.5).abs() < 1.0e-9)
  assert_true((result.solution.x[1] - 2.5).abs() < 1.0e-9)
  assert_true((result.equality_multipliers[0] + 1.5).abs() < 1.0e-9)
  assert_true(result.constraint_violation < 1.0e-9)
  assert_true(result.solution.gradient_norm < 1.0e-9)
}

///|
test "quadratic KKT solve handles redundant constraints" {
  let result = @nlopt4m.equality_constrained_quadratic(
    [[1.0, 0.0], [0.0, 1.0]],
    [0.0, 0.0],
    [[1.0, 1.0], [2.0, 2.0]],
    [2.0, 4.0],
  )
  assert_true((result.solution.x[0] - 1.0).abs() < 1.0e-8)
  assert_true((result.solution.x[1] - 1.0).abs() < 1.0e-8)
  assert_true(result.constraint_violation < 1.0e-8)
  let flat = @nlopt4m.equality_constrained_quadratic(
    [[0.0, 0.0], [0.0, 0.0]],
    [0.0, 0.0],
    [[1.0, 1.0]],
    [2.0],
  )
  assert_true((flat.solution.x[0] - 1.0).abs() < 1.0e-8)
  assert_true((flat.solution.x[1] - 1.0).abs() < 1.0e-8)
}

///|
test "quadratic KKT rejects nonconvex and inconsistent problems" {
  try @nlopt4m.equality_constrained_quadratic([[-1.0]], [0.0], [], []) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected nonconvex Hessian rejection")
  }
  try
    @nlopt4m.equality_constrained_quadratic([[-1.0e-12]], [0.0], [], [])
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected small nonconvex Hessian rejection")
  }
  try
    @nlopt4m.equality_constrained_quadratic([[1.0]], [0.0], [[1.0], [1.0]], [
      1.0, 2.0,
    ])
  catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inconsistent constraints")
  }
}
