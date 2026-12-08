///|
test "SLSQP LSEI solves mixed constraints" {
  let result = @nlopt_slsqp.least_squares_equalities_inequalities(
    [[1.0], [1.0]],
    [1.0],
    [[1.0, 0.0], [0.0, 1.0]],
    [2.0, 0.0],
    [[1.0], [0.0]],
    [0.0],
  )
  guard result is Solution(point, Some(norm), equality, inequality) else {
    fail("expected LSEI solution")
  }
  assert_true((point[0] - 1.5).abs() < 1.0e-12)
  assert_true((point[1] + 0.5).abs() < 1.0e-12)
  assert_true((norm - 1.0).abs() < 1.0e-12)
  assert_true((equality[0] + 0.5).abs() < 1.0e-12)
  assert_eq(inequality[0], 0.0)
  guard @nlopt_slsqp.least_squares_equalities_inequalities(
      [[1.0], [1.0]],
      [1.0],
      [[1.0, 0.0], [0.0, 1.0]],
      [2.0, 0.0],
      [[-1.0], [0.0]],
      [-1.0],
    )
    is Solution(active, Some(active_norm), eq, ineq) else {
    fail("expected active constraint solution")
  }
  assert_true((active[0] - 1.0).abs() < 1.0e-12)
  assert_true(active[1].abs() < 1.0e-12)
  assert_true((active_norm - 1.5.sqrt()).abs() < 1.0e-12)
  assert_true(eq[0].abs() < 1.0e-12)
  assert_true((ineq[0] - 1.0).abs() < 1.0e-12)
}

///|
test "SLSQP LSEI solves equality-only and fully fixed cases" {
  let e = [[1.0, 0.0], [0.0, 1.0]]
  guard @nlopt_slsqp.least_squares_equalities_inequalities(
      [[1.0], [1.0]],
      [1.0],
      e,
      [2.0, 0.0],
      [[], []],
      [],
    )
    is Solution(point, Some(norm), equality, inequality) else {
    fail("expected equality-only solution")
  }
  assert_true((point[0] - 1.5).abs() < 1.0e-12)
  assert_true((point[1] + 0.5).abs() < 1.0e-12)
  assert_true((norm - 0.5.sqrt()).abs() < 1.0e-12)
  assert_true((equality[0] + 0.5).abs() < 1.0e-12)
  assert_eq(inequality, [])
  guard @nlopt_slsqp.least_squares_equalities_inequalities(
      [[1.0, 0.0], [0.0, 1.0]],
      [1.0, 2.0],
      e,
      [2.0, 0.0],
      [[-1.0], [0.0]],
      [0.0],
    )
    is Solution(fixed, None, multipliers, ineq) else {
    fail("expected fully fixed solution without norm")
  }
  assert_eq(fixed, [1.0, 2.0])
  assert_eq(multipliers, [-1.0, 2.0])
  assert_eq(ineq, [0.0])
}

///|
test "SLSQP LSEI reports incompatible and rank-deficient problems" {
  assert_true(
    @nlopt_slsqp.least_squares_equalities_inequalities(
      [[0.0]],
      [1.0],
      [[1.0]],
      [0.0],
      [[]],
      [],
    )
    is RankDeficientEquality,
  )
  assert_true(
    @nlopt_slsqp.least_squares_equalities_inequalities(
      [[]],
      [],
      [[0.0]],
      [1.0],
      [[]],
      [],
    )
    is RankDeficientUnconstrainedObjective,
  )
  assert_true(
    @nlopt_slsqp.least_squares_equalities_inequalities(
      [[]],
      [],
      [[0.0]],
      [1.0],
      [[1.0]],
      [0.0],
    )
    is RankDeficientInequalityObjective,
  )
  assert_true(
    @nlopt_slsqp.least_squares_equalities_inequalities(
      [[]],
      [],
      [[1.0]],
      [0.0],
      [[1.0, -1.0]],
      [1.0, 0.0],
    )
    is Incompatible,
  )
}

///|
test "SLSQP LSEI handles no equalities" {
  guard @nlopt_slsqp.least_squares_equalities_inequalities(
      [[]],
      [],
      [[1.0]],
      [2.0],
      [[1.0]],
      [1.0],
    )
    is Solution(point, Some(norm), equality, inequality) else {
    fail("expected inequality-only solution")
  }
  assert_true((point[0] - 2.0).abs() < 1.0e-12)
  assert_eq(norm, 0.0)
  assert_eq(equality, [])
  assert_eq(inequality, [0.0])
}

///|
test "SLSQP LSEI handles multiple equalities and an active inequality" {
  guard @nlopt_slsqp.least_squares_equalities_inequalities(
      [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
      [2.0, 2.0],
      [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
      [0.0, 0.0, 0.0],
      [[1.0], [0.0], [0.0]],
      [1.0],
    )
    is Solution(point, Some(norm), equality, inequality) else {
    fail("expected LSEI solution")
  }
  for value in point {
    assert_true((value - 1.0).abs() < 1.0e-12)
  }
  assert_true((norm - (17.0 / 3.0).sqrt()).abs() < 1.0e-12)
  assert_true(equality[0].abs() < 1.0e-12)
  assert_true((equality[1] - 1.0).abs() < 1.0e-12)
  assert_true((inequality[0] - 1.0).abs() < 1.0e-12)
}
