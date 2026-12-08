///|
test "SLSQP BFGS updates agree with pinned C LDL operations" {
  let factors = [1.0, 0.0, 1.0]
  let normal = @nlopt_slsqp.update_bfgs(
    factors,
    [1.0, 0.0],
    [2.0, 1.0],
    [[], []],
    [],
    [0.0, 0.0],
  )
  let damped = @nlopt_slsqp.update_bfgs(
    factors,
    [1.0, 0.0],
    [-1.0, 1.0],
    [[], []],
    [],
    [0.0, 0.0],
  )
  for i in 0..<3 {
    assert_true((normal[i] - [2.0, 0.5, 1.0][i]).abs() < 1.0e-12)
    assert_true((damped[i] - [0.2, 2.0, 1.0][i]).abs() < 1.0e-12)
  }
  let constrained = @nlopt_slsqp.update_bfgs(
    factors,
    [1.0, 0.0],
    [3.0, 3.0],
    [[1.0], [2.0]],
    [1.0],
    [0.0, 0.0],
  )
  for i in 0..<3 {
    assert_true((constrained[i] - normal[i]).abs() < 1.0e-12)
  }
}

///|
test "SLSQP BFGS reports zero curvature" {
  try @nlopt_slsqp.update_bfgs([1.0], [0.0], [0.0], [[]], [], [0.0]) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected zero-curvature failure")
  }
}

///|
test "SLSQP BFGS uses nontrivial three-dimensional LDL factors" {
  let actual = @nlopt_slsqp.update_bfgs(
    [2.0, 0.5, -0.25, 1.0, 0.75, 3.0],
    [1.0, 2.0, -1.0],
    [3.0, 0.0, -1.0],
    [[], [], []],
    [],
    [0.0, 0.0, 0.0],
  )
  let expected = [
    2.8712765957446806, -0.025194516487588026, -0.095220452019266377, 0.66413486476472749,
    1.8861924686192477, 0.85690376569037596,
  ]
  for i in 0..<6 {
    assert_true((actual[i] - expected[i]).abs() < 1.0e-12)
  }
}
