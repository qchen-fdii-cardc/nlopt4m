///|
test "Newton-CG minimizes an ill-conditioned quadratic" {
  let result = @nlopt4m.newton_cg(
    x => (0.5 * (x[0] * x[0] + 100.0 * x[1] * x[1]), [x[0], 100.0 * x[1]]),
    (_, v) => [v[0], 100.0 * v[1]],
    [2.0, -3.0],
    cg_tolerance=0.01,
  )
  assert_true(result.solution.termination is GradientTolerance)
  assert_true(result.solution.value < 1.0e-12)
  assert_true(result.hessian_products > 0)
}

///|
test "Newton-CG handles nonpositive curvature and strict objective budget" {
  let result = @nlopt4m.newton_cg(
    x => ((x[0] - 1.0) * (x[0] - 1.0), [2.0 * (x[0] - 1.0)]),
    (_, v) => [-v[0]],
    [0.0],
  )
  assert_true(result.solution.termination is GradientTolerance)
  assert_eq(result.solution.x, [1.0])
  let budget = @nlopt4m.newton_cg(
    x => (x[0] * x[0], [2.0 * x[0]]),
    (_, v) => [2.0 * v[0]],
    [1.0],
    max_evaluations=1,
  )
  assert_true(budget.solution.termination is MaxEvaluations)
  assert_eq(budget.solution.evaluations, 1)
  assert_eq(budget.hessian_products, 0)
}

///|
test "Newton-CG validates Hessian-vector outputs" {
  try
    @nlopt4m.newton_cg(x => (x[0] * x[0], [2.0 * x[0]]), (_, _) => [], [1.0])
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected malformed Hessian-vector result")
  }
}
