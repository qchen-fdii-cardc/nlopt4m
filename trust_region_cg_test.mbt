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

///|
test "standalone Steihaug reports model and termination" {
  let interior = @nlopt4m.steihaug([2.0], 10.0, v => [2.0 * v[0]])
  assert_eq(interior.step, [-1.0])
  assert_eq(interior.value, -1.0)
  assert_true(interior.termination is ResidualTolerance)
  assert_eq(interior.iterations, 1)
  assert_eq(interior.hessian_products, 1)
  let boundary = @nlopt4m.steihaug([2.0], 0.5, v => [2.0 * v[0]])
  assert_eq(boundary.step, [-0.5])
  assert_eq(boundary.value, -0.75)
  assert_true(boundary.termination is Boundary)
  assert_eq(boundary.hessian_products, 1)
  let negative = @nlopt4m.steihaug([1.0], 2.0, v => [-v[0]])
  assert_eq(negative.step, [-2.0])
  assert_eq(negative.value, -4.0)
  assert_true(negative.termination is NegativeCurvature)
  assert_eq(negative.hessian_products, 1)
  let capped = @nlopt4m.steihaug(
    [1.0, 1.0],
    10.0,
    v => [v[0], 4.0 * v[1]],
    max_iterations=1,
  )
  assert_true(capped.termination is MaxIterations)
  assert_eq(capped.iterations, 1)
  assert_eq(capped.hessian_products, 1)
  assert_true((capped.value - -0.4).abs() < 1.0e-12)
  let calls = Ref(0)
  let delayed_negative = @nlopt4m.steihaug([1.0, 0.1], 3.0, v => {
    calls.val += 1
    [v[0], -v[1]]
  })
  assert_true(delayed_negative.termination is NegativeCurvature)
  assert_eq(delayed_negative.iterations, 2)
  assert_eq(calls.val, 2)
  assert_eq(delayed_negative.hessian_products, calls.val)
  let x = delayed_negative.step
  let explicit_model = x[0] + 0.1 * x[1] + 0.5 * (x[0] * x[0] - x[1] * x[1])
  assert_true((delayed_negative.value - explicit_model).abs() < 1.0e-12)
  assert_true((x[0] * x[0] + x[1] * x[1] - 9.0).abs() < 1.0e-12)
  let flat = @nlopt4m.steihaug([1.0], 1.0e200, _ => [0.0])
  assert_eq(flat.value, -1.0e200)
  assert_eq(flat.hessian_products, 1)
}

///|
test "standalone Steihaug validates inputs and zero-gradient work" {
  let calls = Ref(0)
  let zero = @nlopt4m.steihaug([0.0], 1.0, v => {
    calls.val += 1
    [v[0]]
  })
  assert_true(zero.termination is ResidualTolerance)
  assert_eq(zero.hessian_products, 0)
  assert_eq(calls.val, 0)
  try @nlopt4m.steihaug([1.0], 1.0, _ => []) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected malformed Hessian product")
  }
  try
    @nlopt4m.steihaug([1.0], 0.0, _ => {
      calls.val += 1
      [1.0]
    })
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid radius")
  }
  assert_eq(calls.val, 0)
}
