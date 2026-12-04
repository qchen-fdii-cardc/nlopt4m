///|
test "augmented Lagrangian solves nonlinear equality and inequality constraints" {
  let result = @nlopt4m.augmented_lagrangian(
    x => {
      value: x[0] * x[0] + x[1] * x[1],
      gradient: [2.0 * x[0], 2.0 * x[1]],
      constraints: {
        equalities: [x[0] + x[1] - 2.0],
        inequalities: [x[0] * x[0] - 2.25],
        equality_jacobian: [[1.0, 1.0]],
        inequality_jacobian: [[2.0 * x[0], 0.0]],
      },
    },
    [2.0, 0.0],
    max_iterations=200,
  )
  assert_true(result.solution.termination is KktTolerance)
  assert_true((result.solution.x[0] - 1.5).abs() < 1.0e-5)
  assert_true((result.solution.x[1] - 0.5).abs() < 1.0e-5)
  assert_true(result.constraint_violation <= 1.0e-6)
  assert_true(result.complementarity <= 1.0e-6)
  assert_true(result.inequality_multipliers[0] >= 0.0)
}

///|
test "augmented Lagrangian honors budget and rejects invalid Jacobians" {
  let calls = Ref(0)
  let result = @nlopt4m.augmented_lagrangian(
    x => {
      calls.val += 1
      {
        value: x[0] * x[0],
        gradient: [2.0 * x[0]],
        constraints: {
          equalities: [x[0] - 1.0],
          inequalities: [],
          equality_jacobian: [[1.0]],
          inequality_jacobian: [],
        },
      }
    },
    [0.0],
    max_evaluations=2,
  )
  assert_true(result.solution.termination is MaxEvaluations)
  assert_eq(result.solution.evaluations, 2)
  assert_eq(calls.val, 2)
  assert_eq(result.solution.x, [0.0])
  try
    @nlopt4m.augmented_lagrangian(
      _ => {
        value: 0.0,
        gradient: [0.0],
        constraints: {
          equalities: [1.0],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      },
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected malformed Jacobian")
  }
}

///|
test "augmented Lagrangian handles inactive constraints and changing shapes" {
  let stationary = @nlopt4m.augmented_lagrangian(
    x => {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [],
        inequalities: [1.0 - x[0]],
        equality_jacobian: [],
        inequality_jacobian: [[-1.0]],
      },
    },
    [0.0],
    max_evaluations=1,
  )
  assert_true(stationary.solution.termination is KktTolerance)
  assert_eq(stationary.inequality_multipliers, [0.0])
  let calls = Ref(0)
  try
    @nlopt4m.augmented_lagrangian(
      x => {
        calls.val += 1
        {
          value: x[0] * x[0],
          gradient: [2.0 * x[0]],
          constraints: if calls.val == 1 {
            {
              equalities: [x[0] - 1.0],
              inequalities: [],
              equality_jacobian: [[1.0]],
              inequality_jacobian: [],
            }
          } else {
            {
              equalities: [],
              inequalities: [],
              equality_jacobian: [],
              inequality_jacobian: [],
            }
          },
        }
      },
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected changing constraint dimensions to fail")
  }
}

///|
suberror ConstraintCallbackError {
  CallbackFailed
}

///|
test "augmented Lagrangian propagates callback errors and validates options first" {
  let calls = Ref(0)
  let callback : (ArrayView[Double]) -> @nlopt4m.ConstrainedEvaluation raise = _ => {
    calls.val += 1
    raise ConstraintCallbackError::CallbackFailed
  }
  try @nlopt4m.augmented_lagrangian(callback, [0.0], max_evaluations=0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid budget")
  }
  assert_eq(calls.val, 0)
  try @nlopt4m.augmented_lagrangian(callback, [0.0]) catch {
    ConstraintCallbackError::CallbackFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
  assert_eq(calls.val, 1)
  let inner_calls = Ref(0)
  try
    @nlopt4m.augmented_lagrangian(
      x => {
        inner_calls.val += 1
        if inner_calls.val > 1 {
          raise ConstraintCallbackError::CallbackFailed
        }
        {
          value: x[0] * x[0],
          gradient: [2.0 * x[0]],
          constraints: {
            equalities: [x[0] - 1.0],
            inequalities: [],
            equality_jacobian: [[1.0]],
            inequality_jacobian: [],
          },
        }
      },
      [0.0],
    )
  catch {
    ConstraintCallbackError::CallbackFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected inner callback failure")
  }
  assert_eq(inner_calls.val, 2)
}
