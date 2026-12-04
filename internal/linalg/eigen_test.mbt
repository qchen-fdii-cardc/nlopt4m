///|
test "symmetric eigenvalues include positive and negative curvature" {
  let a = [[2.0, 3.0], [3.0, 2.0]]
  let values = @linalg.symmetric_eigenvalues(a)
  values.sort()
  assert_true((values[0] + 1.0).abs() < 1.0e-12)
  assert_true((values[1] - 5.0).abs() < 1.0e-12)
  assert_eq(a, [[2.0, 3.0], [3.0, 2.0]])
}

///|
test "symmetric eigensolver rejects non-symmetric and nonconvergent input" {
  try @linalg.symmetric_eigenvalues([[1.0, 2.0], [0.0, 1.0]]) catch {
    @linalg.LinearAlgebraError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected nonsymmetric input")
  }
  try
    @linalg.symmetric_eigenvalues(
      [[2.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 1.0, 4.0]],
      max_sweeps=1,
    )
  catch {
    @linalg.LinearAlgebraError::NonConvergent => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected a nonconvergence error")
  }
}
