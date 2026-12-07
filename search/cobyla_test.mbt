///|
test "linear-model search restores an inequality and minimizes on its boundary" {
  let result = @nlopt4m.cobyla(
    x => {
      assert_true(x[0] >= 0.0 && x[0] <= 1.0)
      { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], }
    },
    [0.1],
    [0.0],
    [1.0],
    target_value=0.251,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_true(result.x[0] >= 0.5 - 1.0e-6)
  assert_true(result.value <= 0.251)
}

///|
test "linear-model search handles nonlinear equality and inequality constraints" {
  let result = @nlopt4m.cobyla(
    x => {
      let a = x[0] - 0.4
      let b = x[1] - 0.6
      {
        value: a * a + b * b,
        equalities: [x[0] * x[0] + x[1] - 0.76],
        inequalities: [x[0] - 0.2],
      }
    },
    [0.8, 0.8],
    [0.0, 0.0],
    [1.0, 1.0],
    constraint_tolerance=1.0e-4,
    target_value=1.0e-3,
    max_evaluations=3000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_true((result.x[0] * result.x[0] + result.x[1] - 0.76).abs() <= 1.0e-4)
  assert_true(result.x[0] >= 0.2 - 1.0e-4)
}

///|
test "linear-model search handles small-scaled constraints" {
  let result = @nlopt4m.cobyla(
    x => {
      value: x[0] * x[0],
      equalities: [],
      inequalities: [1.0e-12 * (x[0] - 0.5)],
    },
    [0.1],
    [0.0],
    [1.0],
    constraint_tolerance=1.0e-18,
    target_value=0.251,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_true(result.x[0] >= 0.5 - 1.0e-6)
}

///|
test "linear-model search solves the active-constraint benchmark" {
  let result = @nlopt4m.cobyla(
    x => {
      value: x[0] * x[0] + x[1] * x[1],
      equalities: [x[1] - 0.25],
      inequalities: [x[0] - 1.0],
    },
    [1.0, 1.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    constraint_tolerance=1.0e-8,
    max_evaluations=100,
    target_value=1.062501,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.feasible)
  assert_true(result.value <= 1.062501)
}

///|
test "linear-model search budget includes incomplete simplex construction" {
  let calls = Ref(0)
  let result = @nlopt4m.cobyla(
    x => {
      calls.val += 1
      { value: x[0] * x[0] + x[1] * x[1], equalities: [], inequalities: [], }
    },
    [0.8, 0.5],
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(result.iterations, 0)
  assert_eq(calls.val, 2)
  assert_true(result.value < 0.89)
}

///|
test "linear-model search does not report infeasible target success" {
  let result = @nlopt4m.cobyla(
    x => { value: -1.0, equalities: [x[0] + 1.0], inequalities: [], },
    [0.5],
    [0.0],
    [1.0],
    max_evaluations=3,
    target_value=0.0,
  )
  assert_false(result.feasible)
  assert_true(result.termination is MaxEvaluations)
}

///|
test "linear-model search handles fixed coordinates and cancellation" {
  let fixed = @nlopt4m.cobyla(
    _ => { value: 1.0, equalities: [], inequalities: [], },
    [2.0],
    [2.0],
    [2.0],
  )
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  let stopped = @nlopt4m.cobyla(
    x => {
      assert_eq(x[1], 3.0)
      { value: x[0] * x[0], equalities: [], inequalities: [], }
    },
    [0.5, 3.0],
    [0.0, 3.0],
    [1.0, 3.0],
    observer=event => if event.evaluations == 2 { Stop } else { Continue },
  )
  assert_true(stopped.termination is Cancelled)
  assert_eq(stopped.evaluations, 2)
}

///|
suberror CobylaCallbackError {
  CobylaCallbackError
}

///|
test "linear-model search propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.cobyla(
      _ => {
        calls.val += 1
        if calls.val == 2 {
          raise CobylaCallbackError
        }
        { value: 0.0, equalities: [], inequalities: [], }
      },
      [0.5],
      [0.0],
      [1.0],
    )
  catch {
    CobylaCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
}

///|
test "linear-model search rejects changing constraint counts" {
  let calls = Ref(0)
  try
    @nlopt4m.cobyla(
      _ => {
        calls.val += 1
        {
          value: 0.0,
          equalities: if calls.val == 1 {
            []
          } else {
            [0.0]
          },
          inequalities: [],
        }
      },
      [0.5],
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected changing constraint counts to fail")
  }
}
