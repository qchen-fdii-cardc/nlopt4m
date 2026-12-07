///|
test "quadratic interpolation handles coupled coordinates" {
  let result = @nlopt4m.quadratic_search(
    x => {
      assert_true(x[0] >= -2.0 && x[0] <= 2.0)
      assert_true(x[1] >= -2.0 && x[1] <= 2.0)
      let a = x[0] - 0.3
      let b = x[1] + 0.4
      (a + b) * (a + b) + 2.0 * (a - b) * (a - b)
    },
    [1.0, 1.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    target_value=1.0e-8,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-8)
  assert_true(result.evaluations > 6)
}

///|
test "quadratic interpolation handles bound optima and fixed dimensions" {
  let result = @nlopt4m.quadratic_search(
    x => {
      assert_eq(x[1], 3.0)
      (x[0] - 2.0) * (x[0] - 2.0)
    },
    [0.2, 3.0],
    [0.0, 3.0],
    [1.0, 3.0],
    target_value=1.0,
  )
  assert_true(result.termination is TargetReached)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-12)
  let fixed = @nlopt4m.quadratic_search(_ => 1.0, [2.0], [2.0], [2.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
}

///|
test "quadratic interpolation handles negative curvature" {
  let negative = @nlopt4m.quadratic_search(
    x => -x[0] * x[0],
    [0.0],
    [-1.0],
    [1.0],
    target_value=-0.9,
  )
  assert_true(negative.termination is TargetReached)
}

///|
test "quadratic interpolation handles flat objectives" {
  let flat = @nlopt4m.quadratic_search(
    _ => 1.0,
    [0.5],
    [0.0],
    [1.0],
    step_tolerance=1.0e-5,
  )
  assert_true(flat.termination is Stagnated)
  assert_true(flat.evaluations < 1000)
}

///|
test "quadratic interpolation includes partial model evaluations" {
  let calls = Ref(0)
  let result = @nlopt4m.quadratic_search(
    x => {
      calls.val += 1
      x[0] * x[0] + x[1] * x[1]
    },
    [0.8, 0.5],
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.iterations, 0)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
  assert_true(result.value < 0.89)
}

///|
test "quadratic interpolation honors observer cancellation" {
  let result = @nlopt4m.quadratic_search(
    x => x[0] * x[0],
    [0.8],
    [0.0],
    [1.0],
    max_evaluations=2,
    observer=event => if event.evaluations == 2 { Stop } else { Continue },
  )
  assert_true(result.termination is Cancelled)
  assert_eq(result.evaluations, 2)
}

///|
suberror QuadraticSearchCallbackError {
  QuadraticSearchCallbackError
}

///|
test "quadratic interpolation propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.quadratic_search(
      x => {
        calls.val += 1
        if calls.val == 2 {
          raise QuadraticSearchCallbackError
        }
        x[0]
      },
      [0.8],
      [0.0],
      [1.0],
    )
  catch {
    QuadraticSearchCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
}
