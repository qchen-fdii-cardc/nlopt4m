///|
test "NLopt SLSQP public API follows pinned C budget and feasibility" {
  let expected = [0.0, 1.0, 0.5, 0.5, 1.0, 1.0]
  for budget in 1..<=6 {
    let result = @constrained.nlopt_ld_slsqp(
      x => {
        value: x[0] * x[0],
        gradient: [2.0 * x[0]],
        constraints: {
          equalities: [],
          inequalities: [x[0] - 1.0],
          equality_jacobian: [],
          inequality_jacobian: [[1.0]],
        },
      },
      [0.0],
      [-2.0],
      [2.0],
      equality_count=0,
      inequality_count=1,
      max_evaluations=budget,
    )
    assert_true(result.termination is EvaluationLimit)
    assert_eq(result.evaluations, budget)
    assert_true((result.x[0] - expected[budget - 1]).abs() < 1.0e-12)
    assert_true((result.value - result.x[0] * result.x[0]).abs() < 1.0e-12)
    if budget == 1 || budget == 3 || budget == 4 {
      assert_false(result.feasible)
    }
    if budget >= 5 {
      assert_true(result.feasible)
    }
  }
}

///|
test "NLopt SLSQP root export supports target value and constraints" {
  let result = @nlopt4m.nlopt_ld_slsqp(
    x => {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [],
        inequalities: [],
        equality_jacobian: [],
        inequality_jacobian: [],
      },
    },
    [2.0],
    [-(1.0 / 0.0)],
    [1.0 / 0.0],
    equality_count=0,
    inequality_count=0,
    target_value=4.0,
  )
  assert_true(result.termination is StopValue)
  assert_eq(result.evaluations, 3)
  assert_true(result.x[0].abs() < 1.0e-12)
}

///|
test "NLopt SLSQP rejects inconsistent callback shapes" {
  try
    @constrained.nlopt_ld_slsqp(
      _ => {
        value: 0.0,
        gradient: [0.0],
        constraints: {
          equalities: [],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      },
      [0.0],
      [-1.0],
      [1.0],
      equality_count=1,
      inequality_count=0,
    )
  catch {
    @common.OptimizeError::InvalidEvaluation(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected constraint count error")
  }
}

///|
test "NLopt SLSQP rejects too many equalities before evaluation" {
  let mut called = false
  try
    @constrained.nlopt_ld_slsqp(
      _ => {
        called = true
        fail("callback must not run")
      },
      [0.0],
      [-1.0],
      [1.0],
      equality_count=2,
      inequality_count=0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected invalid input")
  }
  assert_false(called)
}

///|
test "NLopt SLSQP matches pinned C mixed equality and inequality" {
  for budget in 1..<=8 {
    let result = @constrained.nlopt_ld_slsqp(
      x => {
        value: x[0] * x[0] + x[1] * x[1],
        gradient: [2.0 * x[0], 2.0 * x[1]],
        constraints: {
          equalities: [x[1] - 0.25],
          inequalities: [x[0] - 1.0],
          equality_jacobian: [[0.0, 1.0]],
          inequality_jacobian: [[1.0, 0.0]],
        },
      },
      [0.0, 0.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      equality_count=1,
      inequality_count=1,
      constraint_tolerance=1.0e-8,
      max_evaluations=budget,
    )
    assert_eq(result.evaluations, budget.min(5))
    if budget <= 5 {
      assert_true(result.termination is EvaluationLimit)
    } else {
      assert_true(result.termination is RoundoffLimited)
    }
    if budget == 1 {
      assert_false(result.feasible)
      assert_eq(result.x, [0.0, 0.0])
    } else {
      assert_true(result.feasible)
      assert_true((result.x[0] - 1.0).abs() < 1.0e-12)
      assert_true((result.x[1] - 0.25).abs() < 1.0e-12)
      assert_true((result.value - 1.0625).abs() < 1.0e-12)
    }
  }
}
