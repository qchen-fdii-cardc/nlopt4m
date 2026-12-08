///|
test "COBYLA initial interpolation predicts pinned C fourth trial" {
  let model = @nlopt_cobyla.linear_model([[2.0, 0.0], [0.0, 2.0]], [
    [2.5, 0.5, 5.0, 1.0, 4.5625],
    [2.0, 1.0, 5.5, 0.5, 5.25],
    [2.0, 1.0, 5.0, 1.0, 3.5625],
  ])
  assert_eq(model.gradients, [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
  assert_eq(model.rhs, [-2.0, -1.0, -5.0, -1.0])
  assert_eq(model.objective_direction, [-2.0, -3.375])
  let result = @nlopt_cobyla.trust_region_step(
    model.gradients,
    model.rhs,
    model.objective_direction,
    0.5,
  )
  assert_true(result.full)
  assert_true((1.0 + result.step[0] - 0.7450988048491336).abs() < 1.0e-12)
  assert_true(
    (0.5 + 0.5 * result.step[1] - 0.28492711659145642).abs() < 1.0e-12,
  )
}

///|
test "COBYLA interpolation rejects invalid or overflowing samples" {
  try @nlopt_cobyla.linear_model([[1.0]], [[0.0]]) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid simplex model")
  }

  try @nlopt_cobyla.linear_model([[1.0e308]], [[1.0e308], [-1.0e308]]) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected interpolation overflow")
  }
}

///|
test "COBYLA interpolation uses inverse rows for coupled coordinates" {
  let model = @nlopt_cobyla.linear_model([[2.0, 1.0], [-1.0, 3.0]], [
    [6.0, -1.0],
    [7.0, 4.0],
    [2.0, 1.0],
  ])
  assert_eq(model.gradients, [[3.0, 19.0]])
  assert_eq(model.rhs, [-2.0])
  assert_eq(model.objective_direction, [7.0, -7.0])
}
