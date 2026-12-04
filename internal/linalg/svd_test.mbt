///|
test "pseudoinverse solves overdetermined and underdetermined systems" {
  let a = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  let tall = @linalg.pseudoinverse_solve(a, [1.0, 2.0, 2.0])
  assert_true((tall[0] - 2.0 / 3.0).abs() < 1.0e-10)
  assert_true((tall[1] - 5.0 / 3.0).abs() < 1.0e-10)
  let wide = @linalg.pseudoinverse_solve([[1.0, 1.0]], [2.0])
  assert_true((wide[0] - 1.0).abs() < 1.0e-10)
  assert_true((wide[1] - 1.0).abs() < 1.0e-10)
  let wide_multiple = @linalg.pseudoinverse_solve(
    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    [14.0, 32.0],
  )
  assert_true((wide_multiple[0] - 1.0).abs() < 1.0e-9)
  assert_true((wide_multiple[1] - 2.0).abs() < 1.0e-9)
  assert_true((wide_multiple[2] - 3.0).abs() < 1.0e-9)
  let wide_six = @linalg.pseudoinverse_solve(
    [
      [1.0, 2.0, -1.0, 0.0, 1.0, 1.0],
      [0.0, 1.0, 2.0, 1.0, -1.0, 0.0],
      [1.0, 0.0, 1.0, -1.0, 2.0, 3.0],
    ],
    [1.0, 14.0, -13.0],
  )
  let expected = [0.0, 4.0, 2.0, 3.0, -3.0, -2.0]
  for i in 0..<expected.length() {
    assert_true((wide_six[i] - expected[i]).abs() < 1.0e-8)
  }
  assert_eq(a, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
}

///|
test "pseudoinverse handles deficient and zero rank" {
  let x = @linalg.pseudoinverse_solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
  assert_true((x[0] - 0.2).abs() < 1.0e-10)
  assert_true((x[1] - 0.4).abs() < 1.0e-10)
  assert_eq(@linalg.pseudoinverse_solve([[0.0, 0.0]], [3.0]), [0.0, 0.0])
}

///|
test "pseudoinverse applies its relative rank tolerance" {
  let a = [[1.0, 0.0], [0.0, 1.0e-10]]
  let kept = @linalg.pseudoinverse_solve(a, [1.0, 1.0e-10])
  assert_true((kept[0] - 1.0).abs() < 1.0e-10)
  assert_true((kept[1] - 1.0).abs() < 1.0e-10)
  let truncated = @linalg.pseudoinverse_solve(
    a,
    [1.0, 1.0e-10],
    relative_tolerance=1.0e-8,
  )
  assert_eq(truncated[1], 0.0)
}

///|
test "pseudoinverse reports a nonconvergent decomposition" {
  try
    @linalg.pseudoinverse_solve(
      [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]],
      [1.0, 2.0, 3.0],
      max_sweeps=1,
    )
  catch {
    @linalg.LinearAlgebraError::NonConvergent => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected a nonconvergence error")
  }
}
