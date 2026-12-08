///|
test "NLopt CCSAQ public entry matches pinned constrained C trajectory" {
  let result = @nlopt4m.nlopt_ld_ccsaq(
    x => {
      let a = x[0] - 0.1
      let b = x[1] - 0.2
      {
        value: a * a + b * b,
        gradient: [2.0 * a, 2.0 * b],
        constraints: {
          equalities: [],
          inequalities: [-(1.0 - x[0] - x[1]), -(x[0] - 0.8)],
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
    max_evaluations=40,
    value_tolerance={ absolute: 0.0, relative: 1.0e-8, },
  )
  assert_eq(result.evaluations, 15)
  assert_eq(result.termination, FunctionTolerance)
  assert_true(result.feasible)
  assert_true((result.x[0] - 0.45001819755450956).abs() < 1.0e-9)
  assert_true((result.x[1] - 0.54998179834896688).abs() < 1.0e-9)
}

///|
test "NLopt CCSAQ supports unconstrained problems" {
  let result = @constrained.nlopt_ld_ccsaq(
    x => {
      let a = x[0] - 0.1
      let b = x[1] - 0.2
      {
        value: a * a + b * b,
        gradient: [2.0 * a, 2.0 * b],
        constraints: {
          equalities: [],
          inequalities: [],
          equality_jacobian: [],
          inequality_jacobian: [],
        },
      }
    },
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    inequality_count=0,
    max_evaluations=5,
  )
  assert_eq(result.evaluations, 5)
  assert_eq(result.termination, EvaluationLimit)
  assert_true(result.feasible)
  assert_true((result.x[0] - 0.099173553719008267).abs() < 1.0e-12)
  assert_true((result.x[1] - 0.19834710743801653).abs() < 1.0e-12)
}

///|
test "NLopt CCSAQ propagates callback errors" {
  try
    @constrained.nlopt_ld_ccsaq(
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
