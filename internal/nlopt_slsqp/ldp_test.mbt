///|
test "SLSQP least distance matches pinned C feasible constraints" {
  let result = @nlopt_slsqp.least_distance([[1.0, 1.0], [1.0, 0.0]], [2.0, 0.0])
  guard result is Solution(point, norm, multipliers) else {
    fail("expected feasible LDP")
  }
  assert_true((point[0] - 1.0).abs() < 1.0e-12)
  assert_true((point[1] - 1.0).abs() < 1.0e-12)
  assert_true((norm - 2.0.sqrt()).abs() < 1.0e-12)
  assert_true((multipliers[0] - 1.0).abs() < 1.0e-12)
  assert_eq(multipliers[1], 0.0)
}

///|
test "SLSQP least distance reports inconsistent and empty constraints" {
  assert_true(
    @nlopt_slsqp.least_distance([[1.0, -1.0]], [1.0, 0.0]) is Incompatible,
  )
  guard @nlopt_slsqp.least_distance([[]], [])
    is Solution(point, norm, multipliers) else {
    fail("expected unconstrained LDP")
  }
  assert_eq(point, [0.0])
  assert_eq(norm, 0.0)
  assert_eq(multipliers, [])
}

///|
test "SLSQP least distance rejects malformed matrices" {
  try @nlopt_slsqp.least_distance([[1.0]], [1.0, 0.0]) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected invalid dimensions")
  }
}
