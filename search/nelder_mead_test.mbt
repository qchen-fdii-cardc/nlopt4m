///|
test "Nelder-Mead solves bounded Rosenbrock" {
  let initial = [-1.2, 1.0]
  let result = @nlopt4m.nelder_mead(
    x => {
      assert_true(x[0] >= -2.0 && x[0] <= 2.0)
      assert_true(x[1] >= -1.0 && x[1] <= 3.0)
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      a * a + 100.0 * b * b
    },
    initial,
    [-2.0, -1.0],
    [2.0, 3.0],
    target_value=1.0e-8,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-8)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-3)
  assert_true((result.x[1] - 1.0).abs() < 1.0e-3)
  assert_eq(initial, [-1.2, 1.0])
}

///|
test "Nelder-Mead retains best evaluated vertex on an interrupted initialization" {
  let count = Ref(0)
  let result = @nlopt4m.nelder_mead(
    x => {
      count.val += 1
      let a = x[0] - 0.2
      let b = x[1] - 0.2
      a * a + b * b
    },
    [0.0, 0.0],
    [-1.0, -1.0],
    [1.0, 1.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(count.val, 2)
  assert_eq(result.iterations, 0)
  assert_true(result.x[0] > 0.0)
  assert_true(result.value < 0.08)
}

///|
test "Nelder-Mead handles fixed coordinates and shrink budget" {
  let fixed = @nlopt4m.nelder_mead(x => x[0] * x[0], [1.0], [1.0], [1.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  let count = Ref(0)
  let limited = @nlopt4m.nelder_mead(
    _ => {
      count.val += 1
      1.0
    },
    [0.0, 0.0, 3.0],
    [-1.0, -1.0, 3.0],
    [1.0, 1.0, 3.0],
    max_evaluations=6,
  )
  assert_true(limited.termination is MaxEvaluations)
  assert_eq(limited.evaluations, 6)
  assert_eq(count.val, 6)
  assert_eq(limited.x[2], 3.0)
}

///|
test "Nelder-Mead rejects an unrepresentable initial simplex" {
  try
    @nlopt4m.nelder_mead(x => x[0], [1.0], [1.0], [1.0000000000000002])
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected collapsed initial simplex error")
  }
}
