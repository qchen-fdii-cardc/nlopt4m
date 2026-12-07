///|
test "unbounded quadratic search reaches a distant coupled minimum" {
  let result = @nlopt4m.unbounded_quadratic_search(
    x => {
      let a = x[0] - 8.0
      let b = x[1] + 6.0
      (a + b) * (a + b) + 2.0 * (a - b) * (a - b)
    },
    [0.0, 0.0],
    initial_step=2.0,
    target_value=1.0e-8,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-8)
  assert_true((result.x[0] - 8.0).abs() < 1.0e-4)
  assert_true((result.x[1] + 6.0).abs() < 1.0e-4)
}

///|
test "unbounded quadratic search follows negative curvature" {
  let result = @nlopt4m.unbounded_quadratic_search(
    x => -x[0] * x[0],
    [0.0],
    target_value=-4.0,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= -4.0)
}

///|
test "unbounded quadratic search accounts for partial models and cancellation" {
  let calls = Ref(0)
  let result = @nlopt4m.unbounded_quadratic_search(
    x => {
      calls.val += 1
      (x[0] - 3.0) * (x[0] - 3.0) + x[1] * x[1]
    },
    [0.0, 0.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
  assert_eq(result.value, 4.0)
  let cancelled = @nlopt4m.unbounded_quadratic_search(x => x[0] * x[0], [2.0], observer=event => {
    if event.evaluations == 2 {
      Stop
    } else {
      Continue
    }
  })
  assert_true(cancelled.termination is Cancelled)
  assert_eq(cancelled.evaluations, 2)
}

///|
test "unbounded quadratic search rejects invalid input before callback" {
  let calls = Ref(0)
  try
    @nlopt4m.unbounded_quadratic_search(
      _ => {
        calls.val += 1
        0.0
      },
      [],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid input")
  }
  assert_eq(calls.val, 0)
}

///|
test "unbounded quadratic search signals overflow instead of evaluating infinity" {
  try
    @nlopt4m.unbounded_quadratic_search(
      _ => 0.0,
      [1.0e308],
      initial_step=1.0e308,
    )
  catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected numerical failure")
  }
}
