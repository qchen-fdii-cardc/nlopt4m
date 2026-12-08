///|
test "SLSQP HFTI matches pinned C overdetermined and rank-deficient systems" {
  let tolerance = 2.22e-16.sqrt()
  let full = @nlopt_slsqp.least_squares_hfti(
    [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
    [1.0, 2.0, 4.0],
    tolerance,
  )
  assert_eq(full.rank, 2)
  assert_true((full.solution[0] - 4.0 / 3.0).abs() < 1.0e-12)
  assert_true((full.solution[1] - 7.0 / 3.0).abs() < 1.0e-12)
  assert_true((full.residual_norm - (1.0 / 3.0).sqrt()).abs() < 1.0e-12)
  let deficient = @nlopt_slsqp.least_squares_hfti(
    [[1.0, 0.0], [2.0, 0.0]],
    [3.0, 1.0],
    tolerance,
  )
  assert_eq(deficient.rank, 1)
  assert_true((deficient.solution[0] - 0.6).abs() < 1.0e-12)
  assert_true((deficient.solution[1] - 1.2).abs() < 1.0e-12)
  assert_true((deficient.residual_norm - 1.0).abs() < 1.0e-12)
}

///|
test "SLSQP HFTI matches pinned C underdetermined and zero-rank systems" {
  let tolerance = 2.22e-16.sqrt()
  let under = @nlopt_slsqp.least_squares_hfti(
    [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    [1.0, 2.0],
    tolerance,
  )
  assert_eq(under.rank, 2)
  assert_true(under.solution[0].abs() < 1.0e-12)
  assert_true((under.solution[1] - 1.0).abs() < 1.0e-12)
  assert_true((under.solution[2] - 1.0).abs() < 1.0e-12)
  assert_eq(under.residual_norm, 0.0)
  let zero = @nlopt_slsqp.least_squares_hfti(
    [[0.0, 0.0]],
    [1.0, 2.0],
    tolerance,
  )
  assert_eq(zero.rank, 0)
  assert_eq(zero.solution, [0.0])
  assert_true((zero.residual_norm - 5.0.sqrt()).abs() < 1.0e-12)
}

///|
test "SLSQP HFTI uses the requested pseudorank threshold" {
  let result = @nlopt_slsqp.least_squares_hfti(
    [[1.0, 0.0], [0.0, 1.0e-9]],
    [1.0, 1.0],
    2.22e-16.sqrt(),
  )
  assert_eq(result.rank, 1)
  assert_eq(result.solution, [1.0, 0.0])
  assert_eq(result.residual_norm, 1.0)
  try @nlopt_slsqp.least_squares_hfti([[1.0]], [1.0, 2.0], 0.0) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected invalid dimensions")
  }
}
