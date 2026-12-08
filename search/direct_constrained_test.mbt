///|
test "constrained DIRECT finds feasible targets from an infeasible center" {
  for locally_biased in [false, true] {
    let objective : (ArrayView[Double]) -> @nlopt4m.ValueConstraints raise = x => {
      value: x[0] * x[0],
      equalities: [],
      inequalities: [x[0] - 0.6],
    }
    let result = if locally_biased {
      @nlopt4m.direct_l_constrained(
        objective,
        [0.0],
        [1.0],
        target_value=0.37,
        max_evaluations=1000,
      )
    } else {
      @nlopt4m.direct_constrained(
        objective,
        [0.0],
        [1.0],
        target_value=0.37,
        max_evaluations=1000,
      )
    }
    assert_true(result.termination is TargetReached)
    assert_true(result.feasible)
    assert_eq(result.violation, 0.0)
    assert_true(result.x[0] >= 0.6)
    assert_true(result.value <= 0.37)
  }
}

///|
test "constrained DIRECT never counts an infeasible target as success" {
  let calls = Ref(0)
  let result = @nlopt4m.direct_constrained(
    x => {
      calls.val += 1
      { value: -1.0, equalities: [], inequalities: [x[0] - 2.0], }
    },
    [0.0],
    [1.0],
    max_evaluations=15,
    target_value=0.0,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_false(result.feasible)
  assert_true(result.violation > 0.0)
  assert_true(result.x[0] > 0.5)
  assert_eq(result.evaluations, 15)
  assert_eq(calls.val, 15)
}

///|
test "constrained DIRECT subdivides a largest box before feasibility" {
  for locally_biased in [false, true] {
    let points : Array[Array[Double]] = []
    let objective : (ArrayView[Double]) -> @nlopt4m.ValueConstraints raise = x => {
      points.push(x.to_owned())
      { value: 0.0, equalities: [], inequalities: [-1.0], }
    }
    let result = if locally_biased {
      @nlopt4m.direct_l_constrained(
        objective,
        [0.0, 0.0],
        [1.0, 1.0],
        max_evaluations=7,
      )
    } else {
      @nlopt4m.direct_constrained(
        objective,
        [0.0, 0.0],
        [1.0, 1.0],
        max_evaluations=7,
      )
    }
    assert_true(result.termination is MaxEvaluations)
    assert_false(result.feasible)
    assert_eq(points.length(), 7)
    assert_true((points[5][0] - 1.0 / 6.0).abs() < 1.0e-12)
    assert_true((points[5][1] - 1.0 / 6.0).abs() < 1.0e-12)
    assert_true((points[6][0] - 1.0 / 6.0).abs() < 1.0e-12)
    assert_true((points[6][1] - 5.0 / 6.0).abs() < 1.0e-12)
  }
}

///|
test "constrained DIRECT honors tolerance and partial evaluation budget" {
  let calls = Ref(0)
  let result = @nlopt4m.direct_constrained(
    x => {
      calls.val += 1
      { value: x[0], equalities: [], inequalities: [x[0] - 0.2], }
    },
    [0.0],
    [1.0],
    constraint_tolerance=0.04,
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_true(result.feasible)
  assert_true(result.x[0] < 0.2)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
}

///|
test "constrained DIRECT handles multiple inequalities and fixed coordinates" {
  let result = @nlopt4m.direct_constrained(
    x => {
      assert_eq(x[2], 3.0)
      {
        value: x[0] * x[0] + x[1] * x[1],
        equalities: [],
        inequalities: [x[0] - 0.3, x[1] - 0.4],
      }
    },
    [0.0, 0.0, 3.0],
    [1.0, 1.0, 3.0],
    target_value=0.28,
    max_evaluations=2000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_true(result.x[0] >= 0.3 && result.x[1] >= 0.4)
  assert_true(result.value <= 0.28)
}

///|
test "constrained DIRECT rejects unsupported or changing constraints" {
  try
    @nlopt4m.direct_constrained(
      _ => { value: 0.0, equalities: [0.0], inequalities: [], },
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected equality rejection")
  }
  let calls = Ref(0)
  try
    @nlopt4m.direct_l_constrained(
      _ => {
        calls.val += 1
        {
          value: 0.0,
          equalities: [],
          inequalities: if calls.val == 1 {
            [0.0]
          } else {
            []
          },
        }
      },
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected changing constraint rejection")
  }
}

///|
test "constrained DIRECT propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.direct_constrained(
      _ => {
        calls.val += 1
        if calls.val == 2 {
          raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed")
        }
        { value: 0.0, equalities: [], inequalities: [1.0], }
      },
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}
