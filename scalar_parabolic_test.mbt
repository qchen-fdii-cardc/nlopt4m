///|
test "safeguarded parabolic search minimizes a smooth interior function" {
  let objective : (Double) -> Double raise = x => (x - 0.4) * (x - 0.4)
  let result = @nlopt4m.minimize_scalar(
    objective,
    -1.0,
    2.0,
    algorithm=Parabolic,
  )
  let golden = @nlopt4m.minimize_scalar(objective, -1.0, 2.0)
  assert_true(result.termination is IntervalTolerance)
  assert_true((result.x - 0.4).abs() < 1.0e-7)
  assert_true(result.evaluations < golden.evaluations)
}

///|
test "parabolic search preserves endpoint best and exact evaluation budgets" {
  let endpoint = @nlopt4m.minimize_scalar(
    x => x,
    -1.0,
    2.0,
    algorithm=Parabolic,
  )
  assert_eq(endpoint.x, -1.0)
  assert_eq(endpoint.lower, -1.0)
  for budget in 1..<=4 {
    let calls = Ref(0)
    let result = @nlopt4m.minimize_scalar(
      x => {
        calls.val += 1
        (x - 0.4) * (x - 0.4)
      },
      -1.0,
      2.0,
      max_evaluations=budget,
      algorithm=Parabolic,
    )
    assert_eq(calls.val, budget)
    assert_eq(result.evaluations, budget)
    assert_true(result.termination is MaxEvaluations)
  }
  let stopped = @nlopt4m.minimize_scalar(
    x => x * x,
    -1.0,
    1.0,
    max_iterations=0,
    algorithm=Parabolic,
  )
  assert_true(stopped.termination is MaxIterations)
  assert_eq(stopped.evaluations, 2)
}
