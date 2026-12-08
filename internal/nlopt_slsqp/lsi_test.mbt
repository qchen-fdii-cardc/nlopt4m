///|
test "SLSQP LSI matches pinned C constrained overdetermined system" {
  let result = @nlopt_slsqp.least_squares_inequalities(
    [[1.0, 0.0, 1.0], [0.0, 2.0, 1.0]],
    [2.0, 0.0, 1.0],
    [[1.0, 1.0], [1.0, 0.0]],
    [3.0, 0.0],
  )
  guard result is Solution(point, norm, multipliers) else {
    fail("expected LSI solution")
  }
  assert_true((point[0] - 2.8).abs() < 1.0e-12)
  assert_true((point[1] - 0.2).abs() < 1.0e-12)
  assert_true((norm - 4.8.sqrt()).abs() < 1.0e-12)
  assert_true((multipliers[0] - 2.8).abs() < 1.0e-12)
  assert_eq(multipliers[1], 0.0)
}

///|
test "SLSQP LSI reports rank deficiency and incompatible constraints" {
  assert_true(
    @nlopt_slsqp.least_squares_inequalities([[0.0, 0.0]], [1.0, 1.0], [[1.0]], [
      0.0,
    ])
    is RankDeficient,
  )
  assert_true(
    @nlopt_slsqp.least_squares_inequalities([[1.0]], [0.0], [[1.0, -1.0]], [
      1.0, 0.0,
    ])
    is Incompatible,
  )
}

///|
test "SLSQP LSI solves without constraints without mutating inputs" {
  let e = [[2.0, 0.0], [1.0, 3.0]]
  let f = [5.0, 6.0]
  let g = [[], []]
  guard @nlopt_slsqp.least_squares_inequalities(e, f, g, [])
    is Solution(point, norm, multipliers) else {
    fail("expected LSI solution")
  }
  assert_true((point[0] - 1.5).abs() < 1.0e-12)
  assert_true((point[1] - 2.0).abs() < 1.0e-12)
  assert_eq(norm, 0.0)
  assert_eq(multipliers, [])
  assert_eq(e, [[2.0, 0.0], [1.0, 3.0]])
  assert_eq(f, [5.0, 6.0])
}

///|
test "SLSQP LSI rejects invalid shapes" {
  try
    @nlopt_slsqp.least_squares_inequalities(
      [[1.0, 0.0], [0.0, 1.0]],
      [1.0, 2.0],
      [[1.0]],
      [0.0],
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected invalid dimensions")
  }
}
