///|
test "BFGS solves an ill-conditioned quadratic" {
  let initial = [8.0, -5.0]
  let result = @nlopt4m.minimize(
    x => {
      let a = x[0] - 1.0
      let b = x[1] + 2.0
      (0.5 * (a * a + 100.0 * b * b), [a, 100.0 * b])
    },
    initial,
    algorithm=Bfgs,
    max_iterations=25,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-6)
  assert_true((result.x[1] + 2.0).abs() < 1.0e-6)
  assert_true(result.evaluations > result.iterations + 1)
  assert_eq(initial, [8.0, -5.0])
}

///|
test "BFGS minimizes Rosenbrock's function" {
  let result = @nlopt4m.minimize(
    x => {
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      (a * a + 100.0 * b * b, [-2.0 * a - 400.0 * x[0] * b, 200.0 * b])
    },
    [-1.2, 1.0],
    algorithm=Bfgs,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-5)
  assert_true((result.x[1] - 1.0).abs() < 1.0e-5)
}

///|
test "BFGS respects the evaluation budget during backtracking" {
  let calls = Ref(0)
  let result = @nlopt4m.minimize(
    x => {
      calls.val += 1
      (50.0 * x[0] * x[0], [100.0 * x[0]])
    },
    [1.0],
    algorithm=Bfgs,
    max_evaluations=3,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 3)
  assert_eq(calls.val, 3)
  assert_eq(result.iterations, 0)
  assert_eq(result.x, [1.0])
}

///|
test "BFGS handles nonconvex curvature" {
  let result = @nlopt4m.minimize(
    x => {
      let v = x[0]
      (v * v * v * v - v * v, [4.0 * v * v * v - 2.0 * v])
    },
    [0.1],
    algorithm=Bfgs,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] * result.x[0] - 0.5).abs() < 1.0e-6)
}

///|
test "BFGS permits a reused gradient buffer" {
  let buffer = [0.0, 0.0]
  let result = @nlopt4m.minimize(
    x => {
      buffer[0] = x[0] - 1.0
      buffer[1] = 100.0 * (x[1] + 2.0)
      (0.5 * ((x[0] - 1.0) * buffer[0] + (x[1] + 2.0) * buffer[1]), buffer)
    },
    [8.0, -5.0],
    algorithm=Bfgs,
    max_iterations=25,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] - 1.0).abs() < 1.0e-6)
  assert_true((result.x[1] + 2.0).abs() < 1.0e-6)
}
