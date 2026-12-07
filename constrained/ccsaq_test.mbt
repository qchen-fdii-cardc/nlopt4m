///|
test "CCSAQ style search restores a nonlinear inequality" {
  let result = @nlopt4m.ccsaq(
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
test "CCSAQ style search adapts nonconservative models" {
  let result = @nlopt4m.ccsaq(
    x => {
      let a = x[0] - 0.25
      {
        value: 100.0 * a * a,
        gradient: [200.0 * a],
        constraints: {
          equalities: [],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      }
    },
    [0.9],
    [0.0],
    [1.0],
    max_evaluations=1000,
  )
  assert_true(result.feasible)
  assert_true(result.value < 1.0e-8)
  assert_true(result.evaluations > result.iterations + 1)
}

///|
test "CCSAQ style search handles bound optima and fixed coordinates" {
  let result = @nlopt4m.ccsaq(
    x => {
      assert_eq(x[1], 3.0)
      {
        value: (x[0] - 2.0) * (x[0] - 2.0),
        gradient: [2.0 * (x[0] - 2.0), 0.0],
        constraints: {
          equalities: [],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      }
    },
    [0.2, 3.0],
    [0.0, 3.0],
    [1.0, 3.0],
  )
  assert_true(result.feasible)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-8)
  assert_true(result.termination is StepStagnation)
}

///|
test "CCSAQ style search enforces evaluation budget and rejects equalities" {
  let calls = Ref(0)
  let limited = @nlopt4m.ccsaq(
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
  assert_true(limited.termination is MaxEvaluations)
  assert_eq(limited.evaluations, 2)
  assert_eq(calls.val, 2)
  try
    @nlopt4m.ccsaq(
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

///|
test "CCSAQ style search handles several scaled inequalities" {
  let result = @nlopt4m.ccsaq(
    x => {
      value: x[0] * x[0] + x[1] * x[1],
      gradient: [2.0 * x[0], 2.0 * x[1]],
      constraints: {
        equalities: [],
        inequalities: [1.0e-12 * (x[0] - 0.4), x[1] - 0.3],
        equality_jacobian: [],
        inequality_jacobian: [[1.0e-12, 0.0], [0.0, 1.0]],
      },
    },
    [0.1, 0.1],
    [0.0, 0.0],
    [1.0, 1.0],
    feasibility_tolerance=1.0e-18,
    max_evaluations=1000,
  )
  assert_true(result.feasible)
  assert_true(result.x[0] >= 0.4 - 1.0e-6)
  assert_true(result.x[1] >= 0.3 - 1.0e-8)
  assert_true(result.value < 0.26)
}

///|
test "CCSAQ style search does not report infeasible constraints as feasible" {
  let result = @nlopt4m.ccsaq(
    x => {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [],
        inequalities: [x[0] - 0.8, 0.2 - x[0]],
        equality_jacobian: [],
        inequality_jacobian: [[1.0], [-1.0]],
      },
    },
    [0.0],
    [0.0],
    [1.0],
    max_evaluations=200,
  )
  assert_false(result.feasible)
  assert_true(result.constraint_violation >= 0.3 - 1.0e-6)
}

///|
suberror CcsaqCallbackError {
  CcsaqCallbackError
}

///|
test "CCSAQ style search propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.ccsaq(
      x => {
        calls.val += 1
        if calls.val == 2 {
          raise CcsaqCallbackError
        }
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
    )
  catch {
    CcsaqCallbackError => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
}
