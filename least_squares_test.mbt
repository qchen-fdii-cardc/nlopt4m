///|
test "LM solves a rectangular fit with a nonzero minimum residual" {
  let solution = @nlopt4m.levenberg_marquardt(
    x => ([x[0] - 1.0, x[0] - 3.0], [[1.0], [1.0]]),
    [0.0],
    gradient_tolerance=1.0e-8,
  )
  assert_true(solution.termination is GradientTolerance)
  assert_true((solution.x[0] - 2.0).abs() < 1.0e-7)
  assert_true((solution.value - 1.0).abs() < 1.0e-10)
}

///|
test "LM handles underdetermined and rank-deficient Jacobians" {
  let solution = @nlopt4m.levenberg_marquardt(
    x => ([x[0] + x[1] - 2.0], [[1.0, 1.0]]),
    [0.0, 0.0],
  )
  assert_true(solution.termination is GradientTolerance)
  assert_true((solution.x[0] + solution.x[1] - 2.0).abs() < 1.0e-6)
  assert_true((solution.x[0] - solution.x[1]).abs() < 1.0e-8)
}

///|
test "LM solves a nonlinear Rosenbrock residual system" {
  let solution = @nlopt4m.levenberg_marquardt(
    x => {
      (
        [10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]],
        [[-20.0 * x[0], 10.0], [-1.0, 0.0]],
      )
    },
    [-1.2, 1.0],
    max_evaluations=1000,
    gradient_tolerance=1.0e-7,
  )
  assert_true(solution.termination is GradientTolerance)
  assert_true(solution.value < 1.0e-12)
}

///|
test "LM respects the budget and validates each callback shape" {
  let calls = Ref(0)
  let limited = @nlopt4m.levenberg_marquardt(
    x => {
      calls.val += 1
      ([x[0] - 1.0], [[1.0]])
    },
    [0.0],
    max_evaluations=1,
  )
  assert_true(limited.termination is MaxEvaluations)
  assert_eq(limited.evaluations, 1)
  assert_eq(calls.val, 1)
  try
    @nlopt4m.levenberg_marquardt(
      _ => {
        calls.val += 1
        ([1.0, 2.0], [[1.0]])
      },
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid Jacobian shape")
  }
  let rejected = @nlopt4m.levenberg_marquardt(
    x => ([x[0] - 1.0], [[-1.0]]),
    [0.0],
    max_evaluations=2,
  )
  assert_true(rejected.termination is MaxEvaluations)
  assert_eq(rejected.x, [0.0])
  assert_eq(rejected.evaluations, 2)
  let count = Ref(0)
  try
    @nlopt4m.levenberg_marquardt(
      x => {
        count.val += 1
        if count.val == 1 {
          ([x[0] - 1.0], [[1.0]])
        } else {
          ([x[0], x[0]], [[1.0], [1.0]])
        }
      },
      [0.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected changing residual dimension to fail")
  }
}
