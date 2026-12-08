///|
test "BOBYQA scaling matches pinned C with reversed axes and tolerances" {
  let scaled = @nlopt_bobyqa.scale_problem(
    [1.0, -2.0, 3.0],
    [-4.0, -10.0, -6.0],
    [5.0, 4.0, 9.0],
    [2.0, -1.0, 0.5],
    0.01,
    [0.1, 0.2, 0.15],
  )
  assert_eq(scaled.scales, [1.0, -0.5, 0.25])
  assert_eq(scaled.point, [1.0, 4.0, 12.0])
  assert_eq(scaled.lower, [-4.0, -8.0, -24.0])
  assert_eq(scaled.upper, [5.0, 20.0, 36.0])
  assert_eq(scaled.initial_radius, 2.0)
  assert_eq(scaled.final_radius, 0.6)
  let uniform = @nlopt_bobyqa.scale_problem(
    [0.0, 1.0],
    [-10.0, -10.0],
    [10.0, 10.0],
    [-2.0, -2.0],
    0.1,
    [0.0, 0.0],
  )
  assert_eq(uniform.scales, [1.0, 1.0])
  assert_eq(uniform.initial_radius, 2.0)
  assert_eq(uniform.final_radius, 0.2)
  let infinity = 1.0 / 0.0
  let unbounded = @nlopt_bobyqa.scale_problem(
    [0.0, 1.0],
    [-infinity, -5.0],
    [infinity, infinity],
    [1.0, -2.0],
    0.0,
    [0.0, 0.0],
  )
  assert_eq(unbounded.lower[0], -infinity)
  assert_eq(unbounded.upper[0], infinity)
  assert_eq(unbounded.lower[1], -infinity)
  assert_eq(unbounded.upper[1], 2.5)
}

///|
test "BOBYQA scaling rejects invalid and unrepresentable scales" {
  try
    @nlopt_bobyqa.scale_problem(
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      [0.0, 1.0],
      0.0,
      [0.0, 0.0],
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected zero step error")
  }
  try
    @nlopt_bobyqa.scale_problem(
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      [1.0e200, 1.0e-200],
      0.0,
      [0.0, 0.0],
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected underflowing scale error")
  }
  try
    @nlopt_bobyqa.scale_problem(
      [0.0, 0.0],
      [-1.0, -1.0e200],
      [1.0, 1.0e200],
      [1.0, 1.0e-200],
      0.0,
      [0.0, 0.0],
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected rescaled bounds overflow")
  }
}
