///|
test "SLSQP quadratic subproblem matches pinned C active bounds" {
  let result = @nlopt_slsqp.quadratic_subproblem(
    [2.0, 0.5, 1.0],
    [-4.0, -2.0],
    [[], []],
    [],
    0,
    [-(1.0 / 0.0), -(1.0 / 0.0)],
    [1.5, 1.0 / 0.0],
    None,
  )
  guard result is Solution(point, multipliers) else {
    fail("expected quadratic solution")
  }
  assert_true((point[0] - 1.5).abs() < 1.0e-12)
  assert_true((point[1] - 1.0 / 3.0).abs() < 1.0e-12)
  assert_true((multipliers[2] - 2.0 / 3.0).abs() < 1.0e-12)
}

///|
test "SLSQP quadratic subproblem matches pinned C equality and restoration" {
  let infinite_lower = [-(1.0 / 0.0), -(1.0 / 0.0)]
  let infinite_upper = [1.0 / 0.0, 1.0 / 0.0]
  guard @nlopt_slsqp.quadratic_subproblem(
      [1.0, 0.0, 1.0],
      [-2.0, 0.0],
      [[1.0], [1.0]],
      [-1.0],
      1,
      infinite_lower,
      infinite_upper,
      None,
    )
    is Solution(point, multipliers) else {
    fail("expected equality solution")
  }
  assert_true((point[0] - 1.5).abs() < 1.0e-12)
  assert_true((point[1] + 0.5).abs() < 1.0e-12)
  assert_true((multipliers[0] + 0.5).abs() < 1.0e-12)
  guard @nlopt_slsqp.quadratic_subproblem(
      [1.0],
      [-2.0, 0.0],
      [[1.0], [1.0]],
      [-1.0],
      1,
      [-(1.0 / 0.0), 0.0],
      [1.0 / 0.0, 1.0],
      Some(2.0),
    )
    is Solution(restored, restoration_multipliers) else {
    fail("expected restoration solution")
  }
  assert_true((restored[0] - 1.0).abs() < 1.0e-12)
  assert_true(restored[1].abs() < 1.0e-12)
  assert_true((restoration_multipliers[0] + 1.0).abs() < 1.0e-12)
  assert_eq(restoration_multipliers[1:], [0.0, 0.0][:])
}

///|
test "SLSQP quadratic subproblem preserves inequality multipliers and failures" {
  let infinity = 1.0 / 0.0
  guard @nlopt_slsqp.quadratic_subproblem(
      [1.0],
      [-2.0],
      [[-1.0]],
      [1.0],
      0,
      [-infinity],
      [infinity],
      None,
    )
    is Solution(point, multipliers) else {
    fail("expected inequality solution")
  }
  assert_true((point[0] - 1.0).abs() < 1.0e-12)
  assert_true((multipliers[0] - 1.0).abs() < 1.0e-12)
  assert_eq(multipliers[1:], [0.0, 0.0][:])
  assert_true(
    @nlopt_slsqp.quadratic_subproblem(
      [1.0],
      [0.0],
      [[1.0, -1.0]],
      [-1.0, 0.0],
      0,
      [-infinity],
      [infinity],
      None,
    )
    is Incompatible,
  )
  try
    @nlopt_slsqp.quadratic_subproblem(
      [-1.0],
      [0.0],
      [[]],
      [],
      0,
      [-infinity],
      [infinity],
      None,
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected invalid LDL factor")
  }
}
