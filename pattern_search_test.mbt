///|
test "pattern search finds a bounded minimum without derivatives" {
  let initial = [0.0, 0.0]
  let result = @nlopt4m.pattern_search(
    x => {
      assert_true(x[0] >= -1.0 && x[0] <= 1.0)
      assert_true(x[1] >= 0.0 && x[1] <= 2.0)
      let a = x[0] - 0.25
      let b = x[1] - 1.5
      a * a + b * b
    },
    initial,
    [-1.0, 0.0],
    [1.0, 2.0],
    target_value=1.0e-8,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-8)
  assert_eq(initial, [0.0, 0.0])
}

///|
test "a budget interruption returns the best trial" {
  let calls = Ref(0)
  let result = @nlopt4m.pattern_search(
    x => {
      calls.val += 1
      let d = x[0] - 0.8
      d * d
    },
    [0.0],
    [-1.0],
    [1.0],
    max_evaluations=3,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 3)
  assert_eq(calls.val, 3)
  assert_eq(result.iterations, 0)
  assert_true(result.x[0] > 0.0)
  assert_true(result.value < 0.64)
}

///|
test "fixed coordinates and target priority are explicit" {
  let result = @nlopt4m.pattern_search(x => x[0] * x[0], [1.0], [1.0], [1.0])
  assert_true(result.termination is Stagnated)
  assert_eq(result.evaluations, 1)
  let target = @nlopt4m.pattern_search(
    _ => 1.0,
    [1.0],
    [1.0],
    [1.0],
    max_evaluations=1,
    target_value=1.0,
  )
  assert_true(target.termination is TargetReached)
  let limited = @nlopt4m.pattern_search(
    x => x[0] * x[0],
    [1.0],
    [-1.0],
    [1.0],
    max_iterations=0,
  )
  assert_true(limited.termination is MaxIterations)
  assert_eq(limited.evaluations, 1)
}

///|
test "pattern search snapshots bounds and safely clamps large coordinates" {
  let lower = [0.0]
  let upper = [1.6e308]
  let result = @nlopt4m.pattern_search(
    x => {
      upper[0] = 0.0
      let d = x[0] / 1.0e308 - 1.6
      d * d
    },
    [1.5e308],
    lower,
    upper,
    target_value=1.0e-28,
  )
  assert_true(result.termination is TargetReached)
  assert_eq(result.x[0], 1.6e308)
}

///|
test "invalid boxes, options, and objective results fail explicitly" {
  try @nlopt4m.pattern_search(_ => 0.0, [0.0], [1.0], [-1.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid bounds")
  }
  try
    @nlopt4m.pattern_search(_ => 0.0, [0.0], [-1.0], [1.0], initial_step=0.0)
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid step")
  }
  try @nlopt4m.pattern_search(_ => 0.0 / 0.0, [0.0], [-1.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite value")
  }
}

///|
suberror PatternCallbackFailure {
  PatternCallbackFailure
}

///|
test "pattern search propagates callback errors" {
  try
    @nlopt4m.pattern_search(_ => raise PatternCallbackFailure, [0.0], [-1.0], [
      1.0,
    ])
  catch {
    PatternCallbackFailure => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}
