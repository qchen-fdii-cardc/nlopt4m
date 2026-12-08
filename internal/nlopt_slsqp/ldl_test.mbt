///|
test "SLSQP LDL updates match pinned C positive and negative cases" {
  let factors = [2.0, 0.5, -0.25, 1.0, 0.75, 3.0]
  let vectors = [[1.0, 2.0, -1.0], [0.5, -0.5, 1.0], [4.0, 1.0, 2.0]]
  let sigmas = [0.5, -0.2, 2.0]
  let expected = [
    [2.5, 0.8, -0.4, 1.9, 0.15789473684210531, 3.7401315789473681],
    [
      1.95, 0.53846153846153844, -0.30769230769230771, 0.88461538461538458, 1.0434782608695652,
      2.339673913043478,
    ],
    [
      34.0, 0.26470588235294118, 0.45588235294117646, 1.1176470588235294, 0.35526315789473684,
      4.4802631578947372,
    ],
  ]
  for case in 0..<3 {
    let updated = @nlopt_slsqp.update_ldl(factors, vectors[case], sigmas[case])
    for i in 0..<6 {
      assert_true((updated[i] - expected[case][i]).abs() < 1.0e-12)
    }
  }
  assert_eq(factors, [2.0, 0.5, -0.25, 1.0, 0.75, 3.0])
  assert_eq(@nlopt_slsqp.update_ldl(factors, vectors[0], 0.0), factors)
}

///|
test "SLSQP LDL rejects invalid factors" {
  try @nlopt_slsqp.update_ldl([0.0], [1.0], 1.0) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected nonpositive diagonal")
  }
}

///|
test "SLSQP LDL safeguards a nonpositive downdate" {
  let updated = @nlopt_slsqp.update_ldl([1.0], [1.0], -2.0)
  assert_true((updated[0] - 1.11e-16).abs() < 1.0e-30)
}
