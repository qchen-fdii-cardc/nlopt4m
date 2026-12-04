///|
test "gradient and quasi-Newton methods solve a quadratic" {
  let algorithms : Array[@nlopt4m.Algorithm] = [
    NormalizedGradient,
    FletcherReeves,
    Dfp,
    Sr1,
    Broyden(0.0),
    Broyden(0.5),
    Broyden(1.0),
  ]
  for algorithm in algorithms {
    let result = @nlopt4m.minimize(
      x => {
        let a = x[0] - 1.0
        let b = x[1] + 2.0
        (0.5 * (a * a + 10.0 * b * b), [a, 10.0 * b])
      },
      [4.0, -3.0],
      algorithm~,
    )
    assert_true(result.termination is GradientTolerance)
    assert_true((result.x[0] - 1.0).abs() < 1.0e-5)
    assert_true((result.x[1] + 2.0).abs() < 1.0e-5)
  }
}

///|
test "quasi-Newton methods minimize Rosenbrock" {
  let algorithms : Array[@nlopt4m.Algorithm] = [Dfp, Sr1, Broyden(0.5)]
  for algorithm in algorithms {
    let result = @nlopt4m.minimize(
      x => {
        let a = 1.0 - x[0]
        let b = x[1] - x[0] * x[0]
        (a * a + 100.0 * b * b, [-2.0 * a - 400.0 * x[0] * b, 200.0 * b])
      },
      [-1.2, 1.0],
      algorithm~,
    )
    assert_true(result.termination is GradientTolerance)
    assert_true(result.value < 1.0e-10)
  }
}

///|
test "Broyden rejects invalid weights before evaluation" {
  let calls = Ref(0)
  try
    @nlopt4m.minimize(
      _ => {
        calls.val += 1
        (0.0, [0.0])
      },
      [1.0],
      algorithm=Broyden(1.1),
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid Broyden weight")
  }
  assert_eq(calls.val, 0)
}
