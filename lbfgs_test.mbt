///|
test "limited-memory BFGS minimizes Rosenbrock" {
  let result = @nlopt4m.minimize(
    x => {
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      (a * a + 100.0 * b * b, [-2.0 * a - 400.0 * x[0] * b, 200.0 * b])
    },
    [-1.2, 1.0],
    algorithm=Lbfgs(5),
    gradient_tolerance=1.0e-5,
    max_iterations=5000,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true(result.value < 1.0e-9)
}

///|
test "limited-memory BFGS rejects zero history before evaluating" {
  let calls = Ref(0)
  try
    @nlopt4m.minimize(
      _ => {
        calls.val += 1
        (0.0, [0.0])
      },
      [1.0],
      algorithm=Lbfgs(0),
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid history size")
  }
  assert_eq(calls.val, 0)
}
