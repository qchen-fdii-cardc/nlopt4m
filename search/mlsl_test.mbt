///|
test "MLSL is reproducible and reaches a bounded target" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    assert_true(x[0] >= -5.0 && x[0] <= 5.0)
    assert_true(x[1] >= -5.0 && x[1] <= 5.0)
    x[0] * x[0] + x[1] * x[1]
  }
  let a = @nlopt4m.mlsl_nelder_mead(
    objective,
    [4.0, 4.0],
    [-5.0, -5.0],
    [5.0, 5.0],
    seed=42UL,
    target_value=1.0e-6,
    max_evaluations=1000,
  )
  let b = @nlopt4m.mlsl_nelder_mead(
    objective,
    [4.0, 4.0],
    [-5.0, -5.0],
    [5.0, 5.0],
    seed=42UL,
    target_value=1.0e-6,
    max_evaluations=1000,
  )
  assert_true(a.termination is TargetReached)
  assert_true(a.value <= 1.0e-6)
  assert_eq(a.x, b.x)
  assert_eq(a.evaluations, b.evaluations)
  assert_eq(a.generations, b.generations)
}

///|
test "MLSL counts evaluations and cancellation inside its local solver" {
  let points : Array[Array[Double]] = []
  let stopped = @nlopt4m.mlsl_nelder_mead(
    x => {
      points.push(x.to_owned())
      x[0] * x[0]
    },
    [0.8],
    [0.0],
    [1.0],
    samples_per_generation=1,
    max_evaluations=3,
    observer=event => if event.evaluations == 3 { Stop } else { Continue },
  )
  assert_true(stopped.termination is Cancelled)
  assert_eq(stopped.evaluations, 3)
  assert_eq(points.length(), 3)
  assert_true(points[2] == points[0] || points[2] == points[1])
  let limited = @nlopt4m.mlsl_nelder_mead(
    x => x[0] * x[0],
    [0.8],
    [0.0],
    [1.0],
    samples_per_generation=1,
    max_generations=1,
    local_max_evaluations=1,
  )
  assert_true(limited.termination is MaxIterations)
  assert_eq(limited.evaluations, 3)
  assert_eq(limited.generations, 1)
  let calls = Ref(0)
  let target = @nlopt4m.mlsl_nelder_mead(
    _ => {
      calls.val += 1
      if calls.val < 3 {
        1.0
      } else {
        0.0
      }
    },
    [0.8],
    [0.0],
    [1.0],
    samples_per_generation=1,
    max_evaluations=3,
    target_value=0.0,
  )
  assert_true(target.termination is TargetReached)
  assert_eq(target.evaluations, 3)
  assert_eq(target.value, 0.0)
}

///|
suberror MlslCallbackError {
  MlslCallbackError
}

///|
test "MLSL propagates callback errors from local searches" {
  let calls = Ref(0)
  try
    @nlopt4m.mlsl_nelder_mead(
      x => {
        calls.val += 1
        if calls.val == 3 {
          raise MlslCallbackError
        }
        x[0]
      },
      [0.8],
      [0.0],
      [1.0],
      samples_per_generation=1,
    )
  catch {
    MlslCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
  assert_eq(calls.val, 3)
}

///|
test "MLSL handles fixed bounds and validates budgets before evaluation" {
  let fixed = @nlopt4m.mlsl_nelder_mead(_ => 1.0, [7.0], [7.0], [7.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  let calls = Ref(0)
  try
    @nlopt4m.mlsl_nelder_mead(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0],
      [-1.0],
      [1.0],
      local_max_evaluations=0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid local budget")
  }
  assert_eq(calls.val, 0)
}
