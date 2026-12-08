///|
test "SLSQP Householder construction and application match pinned C" {
  let u = [3.0, 0.0, 4.0]
  let c = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let up = @nlopt_slsqp.householder(true, 0, 1, 3, u, 0, 1, 0.0, c, 0, 1, 3, 2)
  assert_eq(u[0], -5.0)
  assert_eq(up, 8.0)
  let expected = [-3.0, 2.0, 1.0, -7.2, 5.0, 0.4]
  for i in 0..<6 {
    assert_true((c[i] - expected[i]).abs() < 1.0e-12)
  }
  ignore(@nlopt_slsqp.householder(false, 0, 1, 3, u, 0, 1, up, c, 0, 1, 3, 2))
  for i in 0..<6 {
    assert_true((c[i] - (i + 1).to_double()).abs() < 1.0e-12)
  }
  let us = [99.0, 88.0, 3.0, 77.0, 4.0]
  let cs = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
  let up = @nlopt_slsqp.householder(
    true, 1, 2, 3, us, 0, 2, 0.0, cs, 0, 2, 1, 2,
  )
  assert_eq(up, 8.0)
  assert_eq(us[2], -5.0)
  let expected = [0.0, 0.0, -3.0, -4.4, 1.0, 0.8]
  for i in 0..<6 {
    assert_true((cs[i] - expected[i]).abs() < 1.0e-12)
  }
}

///|
test "SLSQP Householder rejects invalid shapes" {
  try
    @nlopt_slsqp.householder(
      true,
      0,
      1,
      3,
      [1.0, 2.0],
      0,
      1,
      0.0,
      [],
      0,
      1,
      1,
      0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected short vector failure")
  }
}
