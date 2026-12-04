///|
test "backtracking solves a quadratic without changing the initial point" {
  let initial = [4.0, -3.0]
  let result = @nlopt4m.minimize(
    x => {
      let a = x[0] - 1.0
      let b = x[1] + 2.0
      (5.0 * a * a + 0.5 * b * b, [10.0 * a, b])
    },
    initial,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-6)
  assert_true((result.x[1] + 2.0).abs() < 1.0e-6)
  assert_true(result.evaluations > result.iterations + 1)
  assert_eq(initial, [4.0, -3.0])
}

///|
test "budgets count initial and rejected evaluations" {
  let calls = Ref(0)
  let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    calls.val += 1
    (5.0 * x[0] * x[0], [10.0 * x[0]])
  }
  let result = @nlopt4m.minimize(objective, [1.0], max_evaluations=3)
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 3)
  assert_eq(calls.val, 3)
  assert_eq(result.iterations, 0)
  assert_eq(result.x, [1.0])
  let limited = @nlopt4m.minimize(objective, [1.0], max_iterations=0)
  assert_true(limited.termination is MaxIterations)
  assert_eq(limited.evaluations, 1)
  let stationary = @nlopt4m.minimize(objective, [0.0], max_iterations=0)
  assert_true(stationary.termination is GradientTolerance)
}

///|
test "invalid input and callback results raise errors" {
  let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    (x[0] * x[0], [2.0 * x[0]])
  }
  try @nlopt4m.minimize(objective, []) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected empty input to fail")
  }
  try @nlopt4m.minimize(objective, [1.0], gradient_tolerance=0.0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid tolerance to fail")
  }
  try @nlopt4m.minimize(_ => (1.0, []), [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected gradient dimension error")
  }
  try @nlopt4m.minimize(_ => (0.0 / 0.0, [0.0]), [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite value error")
  }
  try @nlopt4m.minimize(_ => (1.0, [1.0 / 0.0]), [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite gradient error")
  }
  try @nlopt4m.minimize(objective, [1.0 / 0.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite initial point error")
  }
}

///|
test "a callback may reuse its gradient buffer" {
  let buffer = [0.0]
  let result = @nlopt4m.minimize(
    x => {
      buffer[0] = 10.0 * x[0]
      (5.0 * x[0] * x[0], buffer)
    },
    [1.0],
  )
  assert_true(result.termination is GradientTolerance)
  assert_true(result.x[0].abs() < 1.0e-6)
}

///|
test "failed line search does not report convergence" {
  try @nlopt4m.minimize(_ => (1.0, [1.0]), [1.0]) catch {
    @nlopt4m.OptimizeError::LineSearchFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected line search failure")
  }
}

///|
suberror CallbackFailure {
  CallbackFailure
}

///|
test "callback errors propagate" {
  try @nlopt4m.minimize(_ => raise CallbackFailure, [1.0]) catch {
    CallbackFailure => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}
