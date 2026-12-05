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

///|
test "unit-step projected gradient norm handles bounds and invalid inputs" {
  let norm = @nlopt4m.projected_gradient_norm(
    [0.9, 0.1, 4.0, 0.5],
    [-4.0, 2.0, -100.0, 0.25],
    [0.0, 0.0, 4.0, 0.0],
    [1.0, 1.0, 4.0, 1.0],
  )
  assert_true((norm - 0.0825.sqrt()).abs() < 1.0e-12)
  assert_eq(@nlopt4m.projected_gradient_norm([1.0], [-4.0], [0.0], [1.0]), 0.0)
  try @nlopt4m.projected_gradient_norm([0.0], [], [-1.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid gradient")
  }
  try @nlopt4m.projected_gradient_norm([2.0], [1.0], [-1.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected infeasible point")
  }
}

///|
test "projected gradient can project the start and use a unit-step mapping" {
  let seen : Array[Double] = []
  let projected = @nlopt4m.projected_gradient(
    x => {
      seen.push(x[0])
      (-4.0 * x[0], [-4.0])
    },
    [2.0],
    [0.0],
    [1.0],
    max_iterations=0,
    project_initial=true,
  )
  assert_eq(seen, [1.0])
  assert_true(projected.termination is GradientTolerance)
  let mapping = @nlopt4m.projected_gradient(
    x => (-4.0 * x[0], [-4.0]),
    [0.9],
    [0.0],
    [1.0],
    gradient_tolerance=0.2,
    unit_step_mapping=true,
  )
  assert_true(mapping.termination is GradientTolerance)
  assert_eq(mapping.iterations, 0)
  assert_true((mapping.gradient_norm - 0.1).abs() < 1.0e-12)
  let default_result = @nlopt4m.projected_gradient(
    x => (-4.0 * x[0], [-4.0]),
    [0.9],
    [0.0],
    [1.0],
    gradient_tolerance=0.2,
  )
  assert_eq(default_result.x, [1.0])
  try
    @nlopt4m.projected_gradient(
      _ => {
        seen.push(-1.0)
        (0.0, [0.0])
      },
      [2.0],
      [1.0],
      [0.0],
      project_initial=true,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unordered bounds")
  }
  assert_eq(seen, [1.0])
}
