///|
test "local strong Wolfe expands steps and preserves strict budgets" {
  let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    let d = x[0] - 5.0
    (0.005 * d * d, [0.01 * d])
  }
  let result = @nlopt4m.minimize(
    objective,
    [0.0],
    algorithm=Lbfgs(5),
    line_search=StrongWolfe,
    max_iterations=1,
  )
  assert_true(result.termination is MaxIterations)
  assert_true(result.x[0] > 0.05)
  assert_true((0.01 * (result.x[0] - 5.0)).abs() <= 0.9 * 0.05)
  assert_true(result.evaluations > 2)
  let limited = @nlopt4m.minimize(
    objective,
    [0.0],
    algorithm=Lbfgs(5),
    line_search=StrongWolfe,
    max_evaluations=2,
  )
  assert_true(limited.termination is MaxEvaluations)
  assert_eq(limited.evaluations, 2)
  assert_eq(limited.x, [0.0])
}

///|
test "Wolfe callback errors propagate rather than becoming budget stops" {
  let calls = Ref(0)
  try
    @nlopt4m.minimize(
      x => {
        calls.val += 1
        if calls.val == 2 {
          raise @nlopt4m.OptimizeError::LineSearchFailed
        }
        (x[0] * x[0], [2.0 * x[0]])
      },
      [1.0],
      line_search=StrongWolfe,
      max_evaluations=2,
    )
  catch {
    @nlopt4m.OptimizeError::LineSearchFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
  assert_eq(calls.val, 2)
}
