///|
test "scalar search finds interior and endpoint minima" {
  let interior = @nlopt4m.minimize_scalar(x => (x - 0.4) * (x - 0.4), -1.0, 2.0)
  assert_true(interior.termination is IntervalTolerance)
  assert_true((interior.x - 0.4).abs() < 1.0e-6)
  assert_true(interior.lower <= interior.x && interior.x <= interior.upper)
  let left = @nlopt4m.minimize_scalar(x => x, -1.0, 2.0)
  assert_true(left.termination is IntervalTolerance)
  assert_eq(left.x, -1.0)
  let right = @nlopt4m.minimize_scalar(x => -x, -1.0, 2.0)
  assert_true(right.termination is IntervalTolerance)
  assert_eq(right.x, 2.0)
}

///|
test "scalar search honors evaluation and iteration limits" {
  let calls = Ref(0)
  let objective : (Double) -> Double raise = x => {
    calls.val += 1
    (x - 0.2) * (x - 0.2)
  }
  let limited = @nlopt4m.minimize_scalar(objective, 0.0, 1.0, max_evaluations=3)
  assert_true(limited.termination is MaxEvaluations)
  assert_eq(limited.evaluations, 3)
  assert_eq(calls.val, 3)
  assert_true(limited.x > 0.3 && limited.x < 0.4)
  let zero_iterations = @nlopt4m.minimize_scalar(
    objective,
    0.0,
    1.0,
    max_iterations=0,
  )
  assert_true(zero_iterations.termination is MaxIterations)
  assert_eq(zero_iterations.evaluations, 2)
  let one_evaluation = @nlopt4m.minimize_scalar(
    objective,
    0.0,
    1.0,
    max_evaluations=1,
  )
  assert_true(one_evaluation.termination is MaxEvaluations)
  assert_eq(one_evaluation.evaluations, 1)
}

///|
test "scalar search rejects invalid inputs and callback values" {
  try @nlopt4m.minimize_scalar(x => x, 1.0, 1.0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid interval")
  }
  try
    @nlopt4m.minimize_scalar(
      x => x,
      0.0,
      1.0,
      absolute_tolerance=0.0,
      relative_tolerance=0.0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid tolerances")
  }
  try @nlopt4m.minimize_scalar(_ => 0.0 / 0.0, 0.0, 1.0) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite value")
  }
}

///|
suberror ScalarCallbackFailure {
  ScalarCallbackFailure
}

///|
test "scalar callback errors propagate" {
  try
    @nlopt4m.minimize_scalar(_ => raise ScalarCallbackFailure, 0.0, 1.0)
  catch {
    ScalarCallbackFailure => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}

///|
test "scalar search reports unrepresentable interval refinement" {
  let result = @nlopt4m.minimize_scalar(
    x => x,
    1.0,
    1.0000000000000002,
    absolute_tolerance=1.0e-320,
    relative_tolerance=0.0,
  )
  assert_true(result.termination is Stagnated)
  assert_eq(result.evaluations, 2)
}
