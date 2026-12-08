///|
test "AGS observes ordered constraints and finds a feasible target" {
  let first = Ref(0)
  let second = Ref(0)
  let objectives = Ref(0)
  let result = @nlopt4m.ags(
    x => {
      objectives.val += 1
      assert_true(x[0] >= 0.25 && x[0] <= 0.75)
      (x[0] - 0.5) * (x[0] - 0.5)
    },
    [
      x => {
        first.val += 1
        x[0] - 0.25
      },
      x => {
        second.val += 1
        assert_true(x[0] >= 0.25)
        0.75 - x[0]
      },
    ],
    [0.0],
    [1.0],
    target_value=1.0e-4,
    max_evaluations=100,
  )
  assert_true(result.feasible)
  assert_true(result.termination is TargetReached)
  assert_true(result.value is Some(value) && value <= 1.0e-4)
  assert_true(result.first_violated is None)
  assert_eq(result.trials, first.val)
  assert_eq(result.constraint_evaluations, first.val + second.val)
  assert_eq(result.objective_evaluations, objectives.val)
}

///|
test "AGS reports infeasibility and strictly counts trial budgets" {
  let objectives = Ref(0)
  let result = @nlopt4m.ags(
    _ => {
      objectives.val += 1
      -1.0
    },
    [x => x[0] - 2.0],
    [0.0],
    [1.0],
    target_value=0.0,
    max_evaluations=17,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_false(result.feasible)
  assert_true(result.value is None)
  assert_true(result.first_violated is Some(0))
  assert_eq(result.violation, 1.0)
  assert_eq(result.trials, 17)
  assert_eq(result.constraint_evaluations, 17)
  assert_eq(result.objective_evaluations, 0)
  assert_eq(objectives.val, 0)
}

///|
test "AGS handles fixed coordinates and tolerance without evaluating infeasible objectives" {
  let feasible = @nlopt4m.ags(
    x => {
      assert_eq(x[0], 3.0)
      x[0]
    },
    [x => x[0] - 3.1],
    [3.0],
    [3.0],
    constraint_tolerance=0.2,
  )
  assert_true(feasible.feasible)
  assert_true(feasible.termination is Stagnated)
  assert_eq(feasible.trials, 1)
  assert_true(feasible.value is Some(3.0))
  let infeasible = @nlopt4m.ags(
    _ => fail("objective must not run"),
    [_ => -1.0],
    [3.0],
    [3.0],
    max_evaluations=1,
  )
  assert_false(infeasible.feasible)
  assert_true(infeasible.termination is MaxEvaluations)
}

///|
test "AGS finds a two-dimensional constrained target" {
  let result = @nlopt4m.ags(
    x => x[0] * x[0] + x[1] * x[1],
    [x => x[0] - 0.3, x => x[1] - 0.4],
    [0.0, 0.0, 2.0],
    [1.0, 1.0, 2.0],
    target_value=0.28,
    max_evaluations=1500,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_eq(result.x[2], 2.0)
  assert_true(result.x[0] >= 0.3 && result.x[1] >= 0.4)
  assert_true(result.value is Some(value) && value <= 0.28)
}

///|
test "AGS rejects invalid options and propagates callback errors" {
  try @nlopt4m.ags(_ => 0.0, [], [0.0], [1.0], reliability=1.0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid option")
  }

  try
    @nlopt4m.ags(
      _ => 0.0,
      [_ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed")],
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
  try
    @nlopt4m.ags(_ => 0.0, [], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [
      1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ])
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected dimension rejection")
  }
}

///|
test "AGS handles initialization limits and non-finite constraints" {
  let calls = Ref(0)
  let limited = @nlopt4m.ags(
    _ => {
      calls.val += 1
      1.0
    },
    [],
    [0.0],
    [1.0],
    max_iterations=0,
  )
  assert_true(limited.termination is MaxIterations)
  assert_eq(limited.trials, 1)
  assert_eq(calls.val, 1)
  let zero = Ref(0.0)
  try
    @nlopt4m.ags(
      _ => fail("objective must not run"),
      [_ => zero.val / zero.val],
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite constraint rejection")
  }
}
