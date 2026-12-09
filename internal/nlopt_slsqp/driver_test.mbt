///|
test "SLSQP driver matches pinned C evaluation limits and roundoff" {
  let infinity = 1.0 / 0.0
  let expected_evaluations = [1, 2, 3, 4, 4]
  let expected_points = [2.0, 2.0, 0.0, 0.0, 0.0]
  for budget in 1..<=5 {
    let result = @nlopt_slsqp.minimize(
      x => {
        value: x[0] * x[0],
        constraints: [],
        gradient: Some([2.0 * x[0]]),
        jacobian: Some([[]]),
      },
      [2.0],
      [-infinity],
      [infinity],
      0,
      [],
      budget,
      None,
      0.0,
      0.0,
      0.0,
      [0.0],
    )
    assert_eq(result.evaluations, expected_evaluations[budget - 1])
    assert_true((result.point[0] - expected_points[budget - 1]).abs() < 1.0e-12)
    assert_true(result.feasible)
    if budget < 5 {
      assert_true(result.stop is EvaluationLimit)
    } else {
      assert_true(result.stop is RoundoffLimited)
    }
  }
}

///|
test "SLSQP driver matches pinned C best infeasible and feasible points" {
  let expected = [0.0, 1.0, 0.5, 0.5, 1.0, 1.0]
  for budget in 1..<=6 {
    let result = @nlopt_slsqp.minimize(
      x => {
        value: x[0] * x[0],
        constraints: [x[0] - 1.0],
        gradient: Some([2.0 * x[0]]),
        jacobian: Some([[1.0]]),
      },
      [0.0],
      [-2.0],
      [2.0],
      0,
      [0.0],
      budget,
      None,
      0.0,
      0.0,
      0.0,
      [0.0],
    )
    assert_eq(result.evaluations, budget)
    assert_true(result.stop is EvaluationLimit)
    assert_true((result.point[0] - expected[budget - 1]).abs() < 1.0e-12)
    if budget == 1 || budget == 3 || budget == 4 {
      assert_false(result.feasible)
    }
    if budget >= 5 {
      assert_true(result.feasible)
    }
  }
}

///|
test "SLSQP driver matches pinned C stop value and relaxed tolerances" {
  let infinity = 1.0 / 0.0
  for case in 0..<5 {
    let target = match case {
      0 => Some(4.0)
      1 => Some(4.0001)
      2 => Some(0.0)
      _ => None
    }
    let result = @nlopt_slsqp.minimize(
      x => {
        value: x[0] * x[0],
        constraints: [],
        gradient: Some([2.0 * x[0]]),
        jacobian: Some([[]]),
      },
      [2.0],
      [-infinity],
      [infinity],
      0,
      [],
      20,
      target,
      0.0,
      if case == 3 {
        1.0e-8
      } else {
        0.0
      },
      0.0,
      [if case == 4 { 1.0e-8 } else { 0.0 }],
    )
    match case {
      0 => {
        assert_true(result.stop is StopValue)
        assert_eq(result.evaluations, 3)
      }
      1 => {
        assert_true(result.stop is StopValue)
        assert_eq(result.evaluations, 1)
      }
      2 => assert_true(result.stop is RoundoffLimited)
      3 => assert_true(result.stop is FunctionTolerance)
      _ => assert_true(result.stop is ParameterTolerance)
    }
  }
}
