///|
test "dense solve handles scaled systems without modifying inputs" {
  let matrix = [[1.0e150, 0.0], [0.0, 1.0e-150]]
  let rhs = [2.0e150, -3.0e-150]
  let x = @nlopt4m.solve_dense(matrix, rhs)
  assert_true((x[0] - 2.0).abs() < 1.0e-12)
  assert_true((x[1] + 3.0).abs() < 1.0e-12)
  assert_eq(matrix, [[1.0e150, 0.0], [0.0, 1.0e-150]])
  assert_eq(rhs, [2.0e150, -3.0e-150])
}

///|
test "dense solve rejects malformed and singular systems" {
  try @nlopt4m.solve_dense([[1.0, 2.0]], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected malformed matrix")
  }
  try @nlopt4m.solve_dense([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]) catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected singular system")
  }
}
