///|
test "StoGO solves a bounded Rosenbrock problem" {
  let result = @nlopt4m.stogo(
    x => {
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      (a * a + 100.0 * b * b, [-2.0 * a - 400.0 * x[0] * b, 200.0 * b])
    },
    [-2.0, -2.0],
    [2.0, 2.0],
    target_value=1.0e-6,
    max_evaluations=2000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-6)
}

///|
test "StoGO finds a low basin of a multimodal objective" {
  let result = @nlopt4m.stogo(
    x => {
      let a = x[0] * x[0] - 1.0
      (a * a + 0.1 * x[0], [4.0 * x[0] * a + 0.1])
    },
    [-2.0],
    [2.0],
    target_value=-0.099,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.x[0] < 0.0 && result.value <= -0.099)
}

///|
test "StoGO respects boundary optima and fixed coordinates" {
  let result = @nlopt4m.stogo(
    x => {
      assert_eq(x[1], 2.0)
      assert_true(x[0] >= 0.0 && x[0] <= 1.0)
      let d = x[0] - 3.0
      (d * d, [2.0 * d, 7.0])
    },
    [0.0, 2.0],
    [1.0, 2.0],
    target_value=4.0,
  )
  assert_true(result.termination is TargetReached)
  assert_eq(result.x[0], 1.0)
  assert_eq(result.value, 4.0)
}

///|
test "StoGO counts partial local searches and propagates errors" {
  let calls = Ref(0)
  let limited = @nlopt4m.stogo(
    x => {
      calls.val += 1
      ((x[0] - 0.7) * (x[0] - 0.7), [2.0 * (x[0] - 0.7)])
    },
    [0.0],
    [1.0],
    max_evaluations=2,
  )
  assert_true(limited.termination is MaxEvaluations)
  assert_eq(limited.evaluations, 2)
  assert_eq(calls.val, 2)
  try @nlopt4m.stogo(_ => (0.0, []), [0.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid gradient")
  }
}

///|
test "random StoGO uses repeatable seeded starts" {
  let trace1 : Array[Array[Double]] = []
  let trace2 : Array[Array[Double]] = []
  let trace3 : Array[Array[Double]] = []
  for (seed, trace) in [(12UL, trace1), (12UL, trace2), (13UL, trace3)] {
    let result = @nlopt4m.stogo_rand(
      x => {
        trace.push(x.to_owned())
        (0.0, [0.0, 0.0])
      },
      [-1.0, -1.0],
      [1.0, 1.0],
      seed~,
      cluster_tolerance=0.0,
      max_iterations=1,
    )
    assert_true(result.termination is MaxIterations)
    assert_eq(result.evaluations, 7)
  }
  assert_eq(trace1, trace2)
  assert_true(trace1 != trace3)
}

///|
test "StoGO validates options and handles zero iteration limit" {
  let result = @nlopt4m.stogo(
    x => (x[0] * x[0], [2.0 * x[0]]),
    [-1.0],
    [1.0],
    max_iterations=0,
  )
  assert_true(result.termination is MaxIterations)
  assert_eq(result.evaluations, 1)
  try
    @nlopt4m.stogo_rand(_ => (0.0, [0.0]), [0.0], [1.0], random_points=0)
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid random count")
  }
}
