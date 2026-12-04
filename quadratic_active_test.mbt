///|
test "active-set QP restores feasibility and finds an inequality optimum" {
  let result = @nlopt4m.quadratic_minimize(
    [[1.0]],
    [-2.0],
    [],
    [],
    [[1.0], [-1.0]],
    [1.0, -1.5],
    [-3.0],
  )
  assert_true(result.solution.termination is KktTolerance)
  assert_true((result.solution.x[0] - 1.5).abs() < 1.0e-6)
  assert_true((result.inequality_multipliers[1] - 0.5).abs() < 1.0e-6)
  assert_true(result.constraint_violation <= 1.0e-6)
}

///|
test "active-set QP supports equalities, redundant rows, and budgets" {
  let result = @nlopt4m.quadratic_minimize(
    [[1.0, 0.0], [0.0, 1.0]],
    [-2.0, -4.0],
    [[1.0, 1.0], [2.0, 2.0]],
    [3.0, 6.0],
    [[1.0, 0.0]],
    [1.0],
    [0.0, 0.0],
  )
  assert_true(result.solution.termination is KktTolerance)
  assert_true((result.solution.x[0] - 1.0).abs() < 1.0e-6)
  assert_true((result.solution.x[1] - 2.0).abs() < 1.0e-6)
  let limited = @nlopt4m.quadratic_minimize(
    [[1.0]],
    [-2.0],
    [],
    [],
    [[1.0]],
    [1.0],
    [-3.0],
    max_evaluations=1,
  )
  assert_true(limited.solution.termination is MaxEvaluations)
  assert_eq(limited.solution.evaluations, 1)
  assert_eq(limited.solution.x, [-3.0])
}

///|
test "active-set QP releases an inequality with a negative multiplier" {
  let result = @nlopt4m.quadratic_minimize(
    [[1.0]],
    [-2.0],
    [],
    [],
    [[1.0]],
    [0.0],
    [0.0],
  )
  assert_true(result.solution.termination is KktTolerance)
  assert_true((result.solution.x[0] - 2.0).abs() < 1.0e-8)
  assert_eq(result.inequality_multipliers[0], 0.0)
}

///|
test "active-set QP respects small-scaled constraint rows" {
  let result = @nlopt4m.quadratic_minimize(
    [[1.0]],
    [-2.0],
    [],
    [],
    [[-1.0e-13]],
    [-1.0e-13],
    [0.0],
    tolerance=1.0e-15,
  )
  assert_true(result.solution.termination is KktTolerance)
  assert_true((result.solution.x[0] - 1.0).abs() < 1.0e-8)
  assert_true((result.inequality_multipliers[0] * 1.0e-13 - 1.0).abs() < 1.0e-8)
}

///|
test "active-set QP rejects infeasible inequalities" {
  try
    @nlopt4m.quadratic_minimize(
      [[1.0]],
      [0.0],
      [],
      [],
      [[1.0], [-1.0]],
      [2.0, -1.0],
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected infeasible inequalities")
  }
  try
    @nlopt4m.quadratic_minimize(
      [[1.0]],
      [0.0],
      [[1.0], [1.0]],
      [1.0, 2.0],
      [],
      [],
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected infeasible equalities")
  }
}
