///|
test "dense trust region minimizes a nonconvex model" {
  let calls = Ref(0)
  let hessians = Ref(0)
  let result = @nlopt4m.trust_region(
    x => {
      calls.val += 1
      let a = x[0]
      (
        a * a * a * a - 2.0 * a * a + x[1] * x[1],
        [4.0 * a * a * a - 4.0 * a, 2.0 * x[1]],
      )
    },
    x => {
      hessians.val += 1
      [[12.0 * x[0] * x[0] - 4.0, 0.0], [0.0, 2.0]]
    },
    [0.1, 1.0],
  )
  assert_true(result.solution.termination is GradientTolerance)
  assert_true((result.solution.x[0] - 1.0).abs() < 1.0e-5)
  assert_true(result.solution.x[1].abs() < 1.0e-5)
  assert_eq(result.solution.evaluations, calls.val)
  assert_eq(result.hessian_evaluations, hessians.val)
}

///|
test "dense trust region respects budgets and rejects invalid Hessians" {
  let calls = Ref(0)
  let result = @nlopt4m.trust_region(
    x => (x[0] * x[0], [2.0 * x[0]]),
    _ => {
      calls.val += 1
      [[2.0]]
    },
    [3.0],
    max_evaluations=1,
  )
  assert_true(result.solution.termination is MaxEvaluations)
  assert_eq(result.solution.evaluations, 1)
  assert_eq(result.hessian_evaluations, 0)
  assert_eq(calls.val, 0)
  try
    @nlopt4m.trust_region(
      x => (x[0] * x[0] + x[1] * x[1], [2.0 * x[0], 2.0 * x[1]]),
      _ => [[1.0, 2.0], [0.0, 1.0]],
      [1.0, 1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid Hessian")
  }
}
