///|
test "ESCH style search is seeded, bounded and reaches a target" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    assert_true(x[0] >= -2.0 && x[0] <= 2.0)
    assert_true(x[1] >= -2.0 && x[1] <= 2.0)
    let a = x[0] - 0.25
    let b = x[1] + 0.5
    a * a + b * b
  }
  let a = @nlopt4m.esch(
    objective,
    [1.0, 1.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    seed=42UL,
    target_value=1.0e-4,
    max_evaluations=10000,
  )
  let b = @nlopt4m.esch(
    objective,
    [1.0, 1.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    seed=42UL,
    target_value=1.0e-4,
    max_evaluations=10000,
  )
  assert_true(a.termination is TargetReached)
  assert_true(a.value <= 1.0e-4)
  assert_true(a.evaluations > 40)
  assert_eq(a.x, b.x)
  assert_eq(a.evaluations, b.evaluations)
}

///|
test "ESCH style search counts partial initialization and generations" {
  let calls = Ref(0)
  let partial = @nlopt4m.esch(
    x => {
      calls.val += 1
      assert_eq(x[1], 3.0)
      x[0] * x[0]
    },
    [0.8, 3.0],
    [0.0, 3.0],
    [1.0, 3.0],
    population_size=2,
    offspring_size=3,
    max_evaluations=3,
  )
  assert_true(partial.termination is MaxEvaluations)
  assert_eq(partial.generations, 0)
  assert_eq(partial.evaluations, 3)
  assert_eq(calls.val, 3)
  let initial = @nlopt4m.esch(
    x => x[0] * x[0],
    [0.5],
    [0.0],
    [1.0],
    max_evaluations=1,
  )
  assert_true(initial.termination is MaxEvaluations)
  assert_eq(initial.x, [0.5])
}

///|
test "ESCH style search honors cancellation and fixed boxes" {
  let stopped = @nlopt4m.esch(
    x => x[0] * x[0],
    [0.8],
    [0.0],
    [1.0],
    max_evaluations=3,
    observer=event => if event.evaluations == 3 { Stop } else { Continue },
  )
  assert_true(stopped.termination is Cancelled)
  assert_eq(stopped.evaluations, 3)
  let fixed = @nlopt4m.esch(_ => 1.0, [2.0], [2.0], [2.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
}

///|
suberror EschCallbackError {
  EschCallbackError
}

///|
test "ESCH style search propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.esch(
      x => {
        calls.val += 1
        if calls.val == 2 {
          raise EschCallbackError
        }
        x[0]
      },
      [0.5],
      [0.0],
      [1.0],
    )
  catch {
    EschCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
}

///|
test "ESCH style search rejects invalid population controls" {
  let calls = Ref(0)
  try
    @nlopt4m.esch(
      _ => {
        calls.val += 1
        0.0
      },
      [0.5],
      [0.0],
      [1.0],
      offspring_size=0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid offspring size")
  }
  assert_eq(calls.val, 0)
}
