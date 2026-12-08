///|
test "principal-axis search minimizes a rotated quadratic" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    let a = x[0] + x[1] - 1.0
    let b = x[0] - x[1] - 2.0
    a * a + 10.0 * b * b
  }
  let result = @nlopt4m.praxis(
    objective,
    [0.0, 0.0],
    target_value=1.0e-6,
    max_evaluations=5000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-6)
  let bounded = @nlopt4m.praxis_bounded(
    objective,
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    target_value=1.0e-6,
    max_evaluations=5000,
  )
  assert_true(bounded.termination is TargetReached)
  assert_true(bounded.value <= 1.0e-6)
}

///|
test "principal-axis search improves a curved Rosenbrock valley" {
  let result = @nlopt4m.praxis(
    x => {
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      a * a + 100.0 * b * b
    },
    [-1.2, 1.0],
    target_value=1.0e-4,
    max_evaluations=10000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-4)
}

///|
test "principal-axis search resolves an ill-conditioned rotated valley" {
  let result = @nlopt4m.praxis(
    x => {
      let a = x[0] + x[1] - 1.0
      let b = x[0] - x[1] - 2.0
      a * a + 10000.0 * b * b
    },
    [0.0, 0.0],
    target_value=1.0e-5,
    max_evaluations=20000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-5)
}

///|
test "bounded principal-axis search respects active bounds and fixed axes" {
  let result = @nlopt4m.praxis_bounded(
    x => {
      assert_true(x[0] >= 0.0 && x[0] <= 1.0)
      assert_eq(x[1], 2.0)
      let d = x[0] - 3.0
      d * d
    },
    [0.5, 2.0],
    [0.0, 2.0],
    [1.0, 2.0],
    target_value=4.0,
  )
  assert_true(result.termination is TargetReached)
  assert_eq(result.x[0], 1.0)
  assert_eq(result.value, 4.0)
}

///|
test "principal-axis search honors partial line budgets" {
  let calls = Ref(0)
  let result = @nlopt4m.praxis(
    x => {
      calls.val += 1
      (x[0] - 1.0) * (x[0] - 1.0)
    },
    [0.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
}

///|
test "principal-axis search propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.praxis(
      _ => {
        calls.val += 1
        if calls.val == 2 {
          raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed")
        }
        0.0
      },
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}

///|
test "principal-axis search handles all fixed coordinates" {
  let result = @nlopt4m.praxis_bounded(x => x[0], [2.0], [2.0], [2.0])
  assert_true(result.termination is Stagnated)
  assert_eq(result.evaluations, 1)
  assert_eq(result.value, 2.0)
}
