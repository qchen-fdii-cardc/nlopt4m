///|
test "projected gradient converges at a boundary and a free minimum" {
  let result = @nlopt4m.projected_gradient(
    x => {
      let a = x[0] - 2.0
      let b = x[1] + 0.25
      (a * a + b * b, [2.0 * a, 2.0 * b, 5.0])
    },
    [0.0, 0.0, 4.0],
    [-1.0, -1.0, 4.0],
    [1.0, 1.0, 4.0],
  )
  assert_true(result.termination is GradientTolerance)
  assert_eq(result.x[0], 1.0)
  assert_true((result.x[1] + 0.25).abs() < 1.0e-6)
  assert_eq(result.x[2], 4.0)
  assert_true(result.gradient_norm <= 1.0e-6)
}

///|
test "projected gradient honors budgets and validates before callback" {
  let calls = Ref(0)
  let result = @nlopt4m.projected_gradient(
    x => {
      calls.val += 1
      (x[0] * x[0], [2.0 * x[0]])
    },
    [1.0],
    [-2.0],
    [2.0],
    max_evaluations=1,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 1)
  assert_eq(calls.val, 1)
  try
    @nlopt4m.projected_gradient(
      _ => {
        calls.val += 1
        (0.0, [0.0])
      },
      [2.0],
      [-1.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected infeasible initial point")
  }
  assert_eq(calls.val, 1)
}
