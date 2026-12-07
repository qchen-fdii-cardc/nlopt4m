///|
test "ISRES solves inequality constrained problems reproducibly" {
  let objective : (ArrayView[Double]) -> @nlopt4m.ValueConstraints raise = x => {
    assert_true(x[0] >= 0.0 && x[0] <= 1.0)
    { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], }
  }
  let a = @nlopt4m.isres(
    objective,
    [0.1],
    [0.0],
    [1.0],
    seed=42UL,
    target_value=0.251,
    max_evaluations=5000,
  )
  let b = @nlopt4m.isres(
    objective,
    [0.1],
    [0.0],
    [1.0],
    seed=42UL,
    target_value=0.251,
    max_evaluations=5000,
  )
  assert_true(a.termination is TargetReached)
  assert_true(a.feasible)
  assert_true(a.x[0] >= 0.5 - 1.0e-6)
  assert_true(a.value <= 0.251)
  assert_eq(a.x, b.x)
  assert_eq(a.evaluations, b.evaluations)
}

///|
test "ISRES handles equality and inequality constraints together" {
  let result = @nlopt4m.isres(
    x => {
      value: (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.8) * (x[1] - 0.8),
      equalities: [x[0] + x[1] - 1.0],
      inequalities: [x[0]],
    },
    [0.5, 0.5],
    [0.0, 0.0],
    [1.0, 1.0],
    seed=4UL,
    constraint_tolerance=0.01,
    target_value=0.01,
    max_evaluations=20000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_true((result.x[0] + result.x[1] - 1.0).abs() <= 0.01)
  assert_true(result.x[0] >= -0.01)
  assert_true(result.evaluations > 60)
}

///|
test "ISRES target cannot be reached by an infeasible point" {
  let result = @nlopt4m.isres(
    x => { value: -1.0, equalities: [x[0] + 1.0], inequalities: [], },
    [0.5],
    [0.0],
    [1.0],
    target_value=0.0,
    max_evaluations=3,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_false(result.feasible)
  assert_eq(result.evaluations, 3)
}

///|
test "ISRES retains the best evaluated point and honors cancellation" {
  let calls = Ref(0)
  let result = @nlopt4m.isres(
    x => {
      calls.val += 1
      { value: x[0], equalities: [], inequalities: [], }
    },
    [0.5],
    [0.0],
    [1.0],
    max_evaluations=3,
    observer=event => if event.evaluations == 3 { Stop } else { Continue },
  )
  assert_true(result.termination is Cancelled)
  assert_eq(result.evaluations, 3)
  assert_eq(calls.val, 3)
  assert_true(result.value <= 0.5)
}

///|
test "ISRES checks constraint dimensions during population initialization" {
  let calls = Ref(0)
  try
    @nlopt4m.isres(
      _ => {
        calls.val += 1
        {
          value: 0.0,
          equalities: if calls.val == 1 {
            []
          } else {
            [0.0]
          },
          inequalities: [],
        }
      },
      [0.5],
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected constraint dimension error")
  }
  assert_eq(calls.val, 2)
}

///|
suberror IsresCallbackError {
  IsresCallbackError
}

///|
test "ISRES propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.isres(
      _ => {
        calls.val += 1
        if calls.val == 2 {
          raise IsresCallbackError
        }
        { value: 0.0, equalities: [], inequalities: [], }
      },
      [0.5],
      [0.0],
      [1.0],
    )
  catch {
    IsresCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
}

///|
test "ISRES reports partial generations and fixed boxes" {
  let partial = @nlopt4m.isres(
    x => {
      assert_eq(x[1], 3.0)
      { value: x[0] * x[0], equalities: [], inequalities: [], }
    },
    [0.5, 3.0],
    [0.0, 3.0],
    [1.0, 3.0],
    population_size=4,
    max_evaluations=5,
  )
  assert_true(partial.termination is MaxEvaluations)
  assert_eq(partial.evaluations, 5)
  assert_eq(partial.generations, 0)
  let fixed = @nlopt4m.isres(
    _ => { value: 1.0, equalities: [], inequalities: [1.0], },
    [2.0],
    [2.0],
    [2.0],
  )
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  assert_true(fixed.feasible)
}

///|
test "ISRES validates options before invoking the callback" {
  let calls = Ref(0)
  try
    @nlopt4m.isres(
      _ => {
        calls.val += 1
        { value: 0.0, equalities: [], inequalities: [], }
      },
      [0.0],
      [-1.0],
      [1.0],
      population_size=3,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid population")
  }
  assert_eq(calls.val, 0)
}
