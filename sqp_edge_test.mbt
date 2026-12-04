///|
test "SQP restoration honors outer and synthetic budgets" {
  let calls = Ref(0)
  let objective : (ArrayView[Double]) -> @nlopt4m.ConstrainedEvaluation raise = x => {
    calls.val += 1
    {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [x[0] * x[0] - 1.0, x[0] - 1.0],
        inequalities: [],
        equality_jacobian: [[2.0 * x[0]], [1.0]],
        inequality_jacobian: [],
      },
    }
  }
  let result = @nlopt4m.sqp_with_restoration(
    objective,
    [0.0],
    max_evaluations=2,
  )
  assert_eq(calls.val, 2)
  assert_eq(result.constrained.solution.evaluations, 2)
  assert_true(result.constrained.solution.termination is MaxEvaluations)
  assert_eq(result.restoration.length(), 1)
  assert_eq(result.subproblem_evaluations, 2)
  calls.val = 0
  try
    @nlopt4m.sqp_with_restoration(
      objective,
      [0.0],
      max_subproblem_evaluations=1,
    )
  catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected synthetic budget failure")
  }
  assert_eq(calls.val, 1)
}

///|
test "SQP rejects changing constraint dimensions" {
  let calls = Ref(0)
  try
    @nlopt4m.sqp_with_restoration(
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
