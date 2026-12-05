///|
test "optional local stagnation tolerances use accepted steps" {
  let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    (0.75 * x[0] * x[0], [1.5 * x[0]])
  }
  let step = @nlopt4m.minimize(
    objective,
    [1.0],
    step_tolerance={ absolute: 0.0, relative: 1.5, },
    value_tolerance={ absolute: 1.0, relative: 0.0, },
  )
  assert_true(step.termination is StepStagnation)
  assert_eq(step.iterations, 1)
  assert_eq(step.x, [-0.5])
  let value = @nlopt4m.minimize(objective, [1.0], value_tolerance={
    absolute: 0.0,
    relative: 0.75,
  })
  assert_true(value.termination is ObjectiveStagnation)
  assert_eq(value.iterations, 1)
  let ordinary = @nlopt4m.minimize(objective, [1.0])
  assert_true(ordinary.termination is GradientTolerance)
  let converged = @nlopt4m.minimize(x => (0.5 * x[0] * x[0], [x[0]]), [1.0], step_tolerance={
    absolute: 100.0,
    relative: 0.0,
  })
  assert_true(converged.termination is GradientTolerance)
}

///|
test "invalid stagnation tolerance is rejected before evaluating" {
  let calls = Ref(0)
  try
    @nlopt4m.minimize(
      x => {
        calls.val += 1
        (x[0] * x[0], [2.0 * x[0]])
      },
      [1.0],
      value_tolerance={ absolute: 0.0, relative: 0.0, },
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid tolerance")
  }
  assert_eq(calls.val, 0)
}

///|
test "Newton-CG supports accepted-step stagnation" {
  let result = @nlopt4m.newton_cg(
    x => (x[0] * x[0] * x[0] * x[0], [4.0 * x[0] * x[0] * x[0]]),
    (x, v) => [12.0 * x[0] * x[0] * v[0]],
    [1.0],
    step_tolerance={ absolute: 1.0, relative: 0.0, },
  )
  assert_true(result.solution.termination is StepStagnation)
  assert_eq(result.solution.iterations, 1)
}

///|
test "trust-region stagnation only considers accepted trials" {
  let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    (0.5 * x[0] * x[0], [x[0]])
  }
  let dense = @nlopt4m.trust_region(objective, _ => [[0.001]], [0.1], step_tolerance={
    absolute: 2.0,
    relative: 0.0,
  })
  let cg = @nlopt4m.trust_region_cg(
    objective,
    (_, v) => [0.001 * v[0]],
    [0.1],
    step_tolerance={ absolute: 2.0, relative: 0.0, },
  )
  assert_true(dense.solution.termination is StepStagnation)
  assert_true(cg.solution.termination is StepStagnation)
  assert_true(dense.solution.evaluations > 2)
  assert_true(cg.solution.evaluations > 2)
  assert_true(dense.solution.x[0] != 0.1)
  assert_true(cg.solution.x[0] != 0.1)
}

///|
test "least-squares stagnation reports accepted steps" {
  let result = @nlopt4m.levenberg_marquardt(
    x => ([x[0] * x[0] - 1.0], [[2.0 * x[0]]]),
    [2.0],
    step_tolerance={ absolute: 2.0, relative: 0.0, },
  )
  assert_true(result.termination is StepStagnation)
  assert_eq(result.iterations, 1)
  assert_true(result.x[0] < 2.0)
}

///|
test "projected gradient supports objective stagnation" {
  let result = @nlopt4m.projected_gradient(
    x => (0.75 * x[0] * x[0], [1.5 * x[0]]),
    [1.0],
    [-10.0],
    [10.0],
    value_tolerance={ absolute: 1.0, relative: 0.0, },
  )
  assert_true(result.termination is ObjectiveStagnation)
  assert_eq(result.iterations, 1)
}

///|
test "constrained methods report outer-step stagnation" {
  let objective : (ArrayView[Double]) -> @nlopt4m.ConstrainedEvaluation raise = x => {
    value: (x[0] - 2.0) * (x[0] - 2.0),
    gradient: [2.0 * (x[0] - 2.0)],
    constraints: {
      equalities: [x[0] * x[0] - 1.0],
      inequalities: [],
      equality_jacobian: [[2.0 * x[0]]],
      inequality_jacobian: [],
    },
  }
  let tolerance : @nlopt4m.Tolerance = { absolute: 100.0, relative: 0.0, }
  let exact = @nlopt4m.equality_newton(
    objective,
    (_, mu) => [[2.0 - 2.0 * mu[0]]],
    [1.5],
    step_tolerance=tolerance,
  )
  let sqp = @nlopt4m.sqp_with_restoration(
    objective,
    [1.5],
    step_tolerance=tolerance,
  )
  let augmented = @nlopt4m.augmented_lagrangian(
    objective,
    [1.5],
    step_tolerance=tolerance,
  )
  assert_true(exact.solution.termination is StepStagnation)
  assert_true(sqp.constrained.solution.termination is StepStagnation)
  assert_true(augmented.solution.termination is StepStagnation)
}
