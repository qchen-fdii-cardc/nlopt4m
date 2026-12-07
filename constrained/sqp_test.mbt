///|
test "SQP solves nonlinear equality and inequality constraints" {
  let result = @nlopt4m.sqp_with_restoration(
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
  )
  let solution = result.constrained
  assert_true(solution.solution.termination is KktTolerance)
  assert_true((solution.solution.x[0] - 1.5).abs() < 1.0e-5)
  assert_true((solution.solution.x[1] - 0.5).abs() < 1.0e-5)
  assert_true(solution.constraint_violation <= 1.0e-6)
  assert_true(solution.complementarity <= 1.0e-6)
  assert_true(solution.inequality_multipliers[0] >= 0.0)
}

///|
test "SQP solves the active-constraint reference probe with reversed inequality" {
  let result = @nlopt4m.sqp_with_restoration(
    x => {
      value: x[0] * x[0] + x[1] * x[1],
      gradient: [2.0 * x[0], 2.0 * x[1]],
      constraints: {
        equalities: [x[1] - 0.25],
        inequalities: [x[0] - 1.0],
        equality_jacobian: [[0.0, 1.0]],
        inequality_jacobian: [[1.0, 0.0]],
      },
    },
    [1.0, 1.0],
  )
  let solution = result.constrained
  assert_true(solution.solution.termination is KktTolerance)
  assert_true((solution.solution.x[0] - 1.0).abs() <= 1.0e-6)
  assert_true((solution.solution.x[1] - 0.25).abs() <= 1.0e-6)
  assert_true((solution.solution.value - 1.0625).abs() <= 1.0e-6)
  assert_true(solution.constraint_violation <= 1.0e-6)
}

///|
test "SQP restores inconsistent linearized equalities" {
  let result = @nlopt4m.sqp_with_restoration(
    x => {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [x[0] * x[0] - 1.0, x[0] - 1.0],
        inequalities: [],
        equality_jacobian: [[2.0 * x[0]], [1.0]],
        inequality_jacobian: [],
      },
    },
    [0.0],
  )
  assert_true(result.constrained.solution.termination is KktTolerance)
  assert_true((result.constrained.solution.x[0] - 1.0).abs() < 1.0e-5)
  assert_true(!result.restoration.is_empty())
  assert_true(
    result.restoration[0].final_violation <
    result.restoration[0].initial_violation,
  )
}

///|
test "SQP keeps the last checkpoint when its evaluation budget ends" {
  let calls = Ref(0)
  let result = @nlopt4m.sqp_with_restoration(
    x => {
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
    },
    [0.0],
    max_evaluations=1,
  )
  assert_eq(calls.val, 1)
  assert_eq(result.constrained.solution.evaluations, 1)
  assert_true(result.constrained.solution.termination is MaxEvaluations)
}
