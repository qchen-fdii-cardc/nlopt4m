///|
test "subplex reaches a bounded target across several subspaces" {
  let result = @nlopt4m.subplex(
    x => {
      for value in x {
        assert_true(value >= -5.0 && value <= 5.0)
      }
      let mut sum = 0.0
      for i in 0..<x.length() {
        let delta = x[i] - (i + 1).to_double() * 0.1
        sum += delta * delta
      }
      sum
    },
    [2.0, -2.0, 3.0, -3.0, 1.0, -1.0],
    [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
    [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
    max_evaluations=10000,
    target_value=1.0e-5,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-5)
  assert_true(result.evaluations <= 10000)
}

///|
test "subplex retains best point when a subspace exhausts the budget" {
  let calls = Ref(0)
  let result = @nlopt4m.subplex(
    x => {
      calls.val += 1
      (x[0] - 0.8) * (x[0] - 0.8)
    },
    [0.5],
    [0.0],
    [1.0],
    max_evaluations=3,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 3)
  assert_eq(calls.val, 3)
  assert_true(result.value < 0.09)
}

///|
test "subplex improves a coupled objective across subspaces" {
  let result = @nlopt4m.subplex(
    x => {
      let a = x[0] + x[5] - 1.0
      let b = x[0] - x[5] - 0.2
      let mut sum = a * a + b * b
      for i in 1..<5 {
        let delta = x[i] - 0.3
        sum += delta * delta
      }
      sum
    },
    [2.0, -2.0, 3.0, -3.0, 1.0, -1.0],
    [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
    [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
    target_value=1.0e-5,
    max_evaluations=10000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-5)
}

///|
test "subplex handles fixed coordinates and observer cancellation" {
  let fixed = @nlopt4m.subplex(_ => 1.0, [2.0], [2.0], [2.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  let cancelled = @nlopt4m.subplex(
    x => {
      assert_eq(x[1], 3.0)
      x[0] * x[0]
    },
    [0.5, 3.0],
    [-1.0, 3.0],
    [1.0, 3.0],
    max_evaluations=3,
    observer=event => if event.evaluations == 3 { Stop } else { Continue },
  )
  assert_true(cancelled.termination is Cancelled)
  assert_eq(cancelled.evaluations, 3)
}

///|
suberror SubplexCallbackError {
  SubplexCallbackError
}

///|
test "subplex propagates errors from a subspace search" {
  let calls = Ref(0)
  try
    @nlopt4m.subplex(
      x => {
        calls.val += 1
        if calls.val == 3 {
          raise SubplexCallbackError
        }
        x[0]
      },
      [0.5],
      [0.0],
      [1.0],
    )
  catch {
    SubplexCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
  assert_eq(calls.val, 3)
}

///|
test "subplex stops after reducing its step on a flat objective" {
  let result = @nlopt4m.subplex(
    _ => 1.0,
    [0.5, 0.5],
    [0.0, 0.0],
    [1.0, 1.0],
    step_tolerance=1.0e-5,
  )
  assert_true(result.termination is Stagnated)
  assert_true(result.evaluations < 1000)
}
