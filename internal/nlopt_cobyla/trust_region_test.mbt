///|
test "NLopt COBYLA trust-region stages match pinned C" {
  let cases : Array[
    (Array[Array[Double]], Array[Double], Array[Double], Array[Double], Bool),
  ] = [
    ([], [], [-1.0, -2.0], [-0.44721359549995804, -0.89442719099991608], true),
    ([[1.0, 0.0], [0.0, 1.0]], [0.5, 0.25], [-1.0, -1.0], [0.5, 0.25], false),
    (
      [[1.0, 0.0], [0.0, 1.0]],
      [1.2, 0.5],
      [-1.0, 0.0],
      [0.96441028637222537, 0.26441028637222541],
      true,
    ),
    (
      [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]],
      [0.0, 0.0, 0.0],
      [1.0, 1.0],
      [0.0, 1.0],
      true,
    ),
    ([[1.0, 0.0], [-1.0, 0.0]], [0.8, 0.8], [0.0, 1.0], [0.0, 1.0], true),
    (
      [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [-1.0, 0.0, 1.0]],
      [0.7, 0.9, -0.4],
      [2.0, -1.0, 1.0],
      [0.62981478758970622, 0.13509260620514688, 0.76490739379485295],
      true,
    ),
  ]
  for case in cases {
    let (a, b, objective, expected, full) = case
    let result = @nlopt_cobyla.trust_region_step(a, b, objective, 1.0)
    assert_eq(result.full, full)
    for i in 0..<expected.length() {
      if (result.step[i] - expected[i]).abs() > 1.0e-12 {
        fail("coordinate \{i}: \{result.step[i]}, expected \{expected[i]}")
      }
    }
  }
}

///|
test "NLopt COBYLA trust-region rejects malformed and nonfinite models" {
  let cases : Array[
    (Array[Array[Double]], Array[Double], Array[Double], Double),
  ] = [
    ([], [], [], 1.0),
    ([], [1.0], [1.0], 1.0),
    ([[1.0, 2.0]], [1.0], [1.0], 1.0),
    ([], [], [1.0], 0.0),
    ([], [], [1.0 / 0.0], 1.0),
  ]
  for case in cases {
    let (a, b, objective, radius) = case
    try @nlopt_cobyla.trust_region_step(a, b, objective, radius) catch {
      @common.OptimizeError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected invalid trust-region model")
    }
  }
}

///|
test "NLopt COBYLA trust-region handles a zero gradient" {
  let result = @nlopt_cobyla.trust_region_step([], [], [0.0, 0.0], 1.0)
  assert_eq(result.step, [0.0, 0.0])
  assert_false(result.full)
}

///|
test "NLopt COBYLA trust-region reports numerical overflow" {
  try @nlopt_cobyla.trust_region_step([], [], [1.0], 1.0e308) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected numerical failure")
  }
}
