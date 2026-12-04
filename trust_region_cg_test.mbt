///|
test "trust-region CG converges on an ill-conditioned quadratic" {
  let result = @nlopt4m.trust_region_cg(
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
test "trust-region CG follows negative curvature to a boundary" {
  let result = @nlopt4m.trust_region_cg(
    x => {
      let a = x[0]
      (a * a * a * a - a * a, [4.0 * a * a * a - 2.0 * a])
    },
    (x, v) => [(12.0 * x[0] * x[0] - 2.0) * v[0]],
    [0.1],
    initial_radius=0.2,
  )
  assert_true(result.solution.termination is GradientTolerance)
  assert_true((result.solution.x[0] - 0.5.sqrt()).abs() < 1.0e-5)
}

///|
test "trust-region CG counts rejected trials and checks Hessian products" {
  let result = @nlopt4m.trust_region_cg(
    x => ((x[0] - 1.0) * (x[0] - 1.0), [2.0 * (x[0] - 1.0)]),
    (_, v) => [100.0 * v[0]],
    [0.0],
    max_evaluations=1,
  )
  assert_true(result.solution.termination is MaxEvaluations)
  assert_eq(result.hessian_products, 0)
  let rejected = @nlopt4m.trust_region_cg(
    x => ((x[0] + 1.0) * (x[0] + 1.0), [-2.0 * (x[0] + 1.0)]),
    (_, v) => [2.0 * v[0]],
    [0.0],
    max_evaluations=2,
  )
  assert_true(rejected.solution.termination is MaxEvaluations)
  assert_eq(rejected.solution.x, [0.0])
  assert_eq(rejected.solution.iterations, 1)
  assert_eq(rejected.radius, 0.25)
  try
    @nlopt4m.trust_region_cg(x => (x[0] * x[0], [2.0 * x[0]]), (_, _) => [], [
      1.0,
    ])
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected malformed Hessian-vector result")
  }
}
