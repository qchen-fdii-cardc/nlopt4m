///|
test "NLopt MMA public API matches constrained pinned C result" {
  let result = @constrained.nlopt_ld_mma(
    x => {
      let a = x[0] - 0.1
      let b = x[1] - 0.2
      {
        value: a * a + b * b,
        gradient: [2.0 * a, 2.0 * b],
        constraints: {
          equalities: [],
          inequalities: [x[0] + x[1] - 1.0, 0.8 - x[0]],
          equality_jacobian: [],
          inequality_jacobian: [[1.0, 1.0], [-1.0, 0.0]],
        },
      }
    },
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    inequality_count=2,
    constraint_tolerance=1.0e-8,
    max_evaluations=12,
  )
  assert_eq(result.termination, EvaluationLimit)
  assert_eq(result.evaluations, 12)
  assert_true(result.feasible)
  assert_true((result.x[0] - 0.48229238952752806).abs() < 1.0e-12)
  assert_true((result.x[1] - 0.91831983143847451).abs() < 1.0e-12)
  assert_true((result.value - 0.66213085132846561).abs() < 1.0e-12)
}

///|
test "NLopt MMA root export supports unconstrained minimization" {
  let result = @nlopt4m.nlopt_ld_mma(
    x => {
      let a = x[0] - 0.25
      let b = x[1] + 0.5
      {
        value: a * a + 3.0 * b * b,
        gradient: [2.0 * a, 6.0 * b],
        constraints: {
          equalities: [],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      }
    },
    [1.0, 1.0],
    [-2.0, -3.0],
    [2.0, 3.0],
    inequality_count=0,
    max_evaluations=12,
  )
  assert_eq(result.evaluations, 12)
  assert_true(result.feasible)
  assert_true((result.x[0] - 0.25086699215339142).abs() < 1.0e-12)
  assert_true((result.x[1] - -0.5000413207466945).abs() < 1.0e-12)
}

///|
test "NLopt MMA rejects equality constraints and nonfinite callback values" {
  try
    @constrained.nlopt_ld_mma(
      _ => {
        value: 0.0,
        gradient: [0.0],
        constraints: {
          equalities: [0.0],
          inequalities: [],
          equality_jacobian: [[0.0]],
          inequality_jacobian: [],
        },
      },
      [0.0],
      [-1.0],
      [1.0],
      inequality_count=0,
    )
  catch {
    @common.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unsupported equality error")
  }
  try
    @constrained.nlopt_ld_mma(
      _ => {
        value: 0.0,
        gradient: [0.0],
        constraints: {
          equalities: [],
          inequalities: [0.0 / 0.0],
          equality_jacobian: [],
          inequality_jacobian: [[0.0]],
        },
      },
      [0.0],
      [-1.0],
      [1.0],
      inequality_count=1,
    )
  catch {
    @common.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid constraint error")
  }
}

///|
test "NLopt MMA validates options before invoking callback" {
  let called = Ref(false)
  try
    @constrained.nlopt_ld_mma(
      _ => {
        called.val = true
        {
          value: 0.0,
          gradient: [0.0],
          constraints: {
            equalities: [],
            inequalities: [],
            equality_jacobian: [],
            inequality_jacobian: [],
          },
        }
      },
      [0.0],
      [-1.0],
      [1.0],
      inequality_count=0,
      max_evaluations=0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid evaluation limit")
  }
  assert_false(called.val)
}

///|
test "NLopt MMA propagates callback errors" {
  try
    @constrained.nlopt_ld_mma(
      _ => raise @common.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [-1.0],
      [1.0],
      inequality_count=1,
    )
  catch {
    @common.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected callback error")
  }
}
