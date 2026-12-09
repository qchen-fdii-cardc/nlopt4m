///|
test "random StoGO population controls reference sampling" {
  let populations = [1, 5, 7]
  let expected = [
    [0.0, 0.0],
    [0.20223002348641761, 0.41614515559209098],
    [0.66488528160084348, -0.57532177864344769],
  ]
  for i in 0..<populations.length() {
    let result = @nlopt4m.nlopt_gd_stogo_rand(
      x => (x[0] * x[0] + x[1] * x[1], [2.0 * x[0], 2.0 * x[1]]),
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      seed=42UL,
      random_points=populations[i],
      max_evaluations=1,
    )
    assert_eq(result.evaluations, 1)
    for j in 0..<2 {
      assert_true((result.x[j] - expected[i][j]).abs() < 1.0e-12)
    }
  }
}

///|
test "StoGO reports invalid gradients and box limit" {
  try @nlopt4m.nlopt_gd_stogo(_ => (0.0, []), [0.0], [-1.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected invalid gradient")
  }
  let result = @nlopt4m.nlopt_gd_stogo(
    _ => (1.0, [0.0]),
    [0.0],
    [-1.0],
    [1.0],
    max_evaluations=100,
    max_boxes=1,
  )
  assert_true(result.termination is BoxLimit)
  assert_true(result.evaluations < 100)
}
