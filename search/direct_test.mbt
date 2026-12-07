///|
test "DIRECT reaches a bounded target and preserves input bounds" {
  let lower = [-1.0, -1.0]
  let upper = [1.0, 1.0]
  let result = @nlopt4m.direct(
    x => {
      assert_true(x[0] >= -1.0 && x[0] <= 1.0)
      assert_true(x[1] >= -1.0 && x[1] <= 1.0)
      (x[0] - 0.25) * (x[0] - 0.25) + (x[1] + 0.5) * (x[1] + 0.5)
    },
    lower,
    upper,
    max_evaluations=2000,
    target_value=1.0e-5,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-5)
  assert_true(result.evaluations <= 2000)
  assert_eq(lower, [-1.0, -1.0])
  assert_eq(upper, [1.0, 1.0])
}

///|
test "DIRECT keeps the best point when a subdivision exhausts the budget" {
  let calls = Ref(0)
  let result = @nlopt4m.direct(
    x => {
      calls.val += 1
      (x[0] - 0.1) * (x[0] - 0.1)
    },
    [0.0],
    [1.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
  assert_eq(result.iterations, 0)
  assert_true(result.x[0] < 0.5)
  assert_true(result.value < 0.01)
}

///|
test "DIRECT divides better dimensions first" {
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.direct(
    x => {
      points.push(x.to_owned())
      x[0] + 10.0 * x[1]
    },
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=6,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(points.length(), 6)
  assert_eq(points[0], [0.5, 0.5])
  assert_true((points[5][0] - 1.0 / 6.0).abs() < 1.0e-15)
  assert_true((points[5][1] - 1.0 / 6.0).abs() < 1.0e-15)
}

///|
test "DIRECT handles fixed coordinates and rejects invalid settings" {
  let fixed = @nlopt4m.direct(x => x[0] * x[0], [1.0], [1.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  let tiny = @nlopt4m.direct(_ => 1.0, [1.0], [1.0000000000000002])
  assert_true(tiny.termination is Stagnated)
  assert_eq(tiny.evaluations, 1)
  try @nlopt4m.direct(_ => 0.0, [0.0], [1.0], epsilon=-1.0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid epsilon")
  }
  try @nlopt4m.direct(_ => 0.0, [1.0], [0.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid bounds")
  }
}

///|
test "DIRECT handles negative multimodal objectives and target priority" {
  let result = @nlopt4m.direct(
    x => {
      let global_distance = x[0] - 0.8
      let local_distance = x[0] - 0.2
      (global_distance * global_distance - 1.0).min(
        local_distance * local_distance - 0.9,
      )
    },
    [0.0],
    [1.0],
    target_value=-0.9999,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= -0.9999)
  let immediate = @nlopt4m.direct(
    _ => -1.0,
    [0.0],
    [1.0],
    target_value=-1.0,
    max_evaluations=1,
  )
  assert_true(immediate.termination is TargetReached)
}

///|
test "DIRECT rejects non-finite objectives and propagates callback errors" {
  try @nlopt4m.direct(_ => 0.0 / 0.0, [0.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid evaluation")
  }
  try
    @nlopt4m.direct(
      _ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
}
