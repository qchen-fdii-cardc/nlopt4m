///|
test "moving asymptotes restore a nonlinear inequality" {
  let result = @nlopt4m.mma(
    x => {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [],
        inequalities: [x[0] * x[0] - 0.25],
        equality_jacobian: [],
        inequality_jacobian: [[2.0 * x[0]]],
      },
    },
    [0.2],
    [0.0],
    [1.0],
    max_evaluations=1000,
  )
  assert_true(result.feasible)
  assert_true(result.constraint_violation <= 1.0e-6)
  assert_true(result.value <= 0.251)
}

///|
test "moving asymptotes handle scaled inequalities and fixed bounds" {
  let result = @nlopt4m.mma(
    x => {
      assert_eq(x[2], 3.0)
      {
        value: x[0] * x[0] + x[1] * x[1],
        gradient: [2.0 * x[0], 2.0 * x[1], 0.0],
        constraints: {
          equalities: [],
          inequalities: [1.0e-12 * (x[0] - 0.4), x[1] - 0.3],
          equality_jacobian: [],
          inequality_jacobian: [[1.0e-12, 0.0, 0.0], [0.0, 1.0, 0.0]],
        },
      }
    },
    [0.1, 0.1, 3.0],
    [0.0, 0.0, 3.0],
    [1.0, 1.0, 3.0],
    feasibility_tolerance=1.0e-18,
    max_evaluations=2000,
  )
  assert_true(result.feasible)
  assert_true(result.x[0] >= 0.4 - 1.0e-6)
  assert_true(result.x[1] >= 0.3 - 1.0e-8)
  assert_true(result.value < 0.26)
}

///|
test "moving asymptotes respect evaluation limits" {
  let calls = Ref(0)
  let result = @nlopt4m.mma(
    x => {
      calls.val += 1
      {
        value: x[0] * x[0],
        gradient: [2.0 * x[0]],
        constraints: {
          equalities: [],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      }
    },
    [0.8],
    [0.0],
    [1.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
}

///|
test "moving asymptotes reject equality constraints" {
  try
    @nlopt4m.mma(
      x => {
        value: x[0] * x[0],
        gradient: [2.0 * x[0]],
        constraints: {
          equalities: [x[0]],
          inequalities: [],
          equality_jacobian: [[1.0]],
          inequality_jacobian: [],
        },
      },
      [0.8],
      [0.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected equality constraint rejection")
  }
}
