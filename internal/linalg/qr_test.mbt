///|
test "QR solves a tall least-squares problem without modifying inputs" {
  let a = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  let b = [1.0, 2.0, 2.0]
  let x = @linalg.least_squares(a, b)
  assert_true((x[0] - 2.0 / 3.0).abs() < 1.0e-12)
  assert_true((x[1] - 5.0 / 3.0).abs() < 1.0e-12)
  assert_eq(a, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
  assert_eq(b, [1.0, 2.0, 2.0])
}

///|
test "QR handles differently scaled columns" {
  let x = @linalg.least_squares([[1.0e150, 0.0], [0.0, 1.0e-150]], [
    2.0e150, -3.0e-150,
  ])
  assert_true((x[0] - 2.0).abs() < 1.0e-12)
  assert_true((x[1] + 3.0).abs() < 1.0e-12)
}

///|
test "QR rejects rank-deficient or malformed systems" {
  try @linalg.least_squares([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]) catch {
    @linalg.LinearAlgebraError::Singular => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected singular system")
  }
  try @linalg.least_squares([[1.0], [1.0, 2.0]], [1.0, 2.0]) catch {
    @linalg.LinearAlgebraError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected malformed matrix")
  }
}
