///|
test "NEWUOA unbounded geometry step matches pinned C" {
  let cases : Array[(Int32, Int32, Double, Array[Double], Double)] = [
    (
      1,
      2,
      0.6,
      [-0.39922978960887351, -0.44790130061080929],
      0.73000000000000009,
    ),
    (
      2,
      2,
      0.6,
      [-0.24706726154204259, -0.5467703066865609],
      0.55000000000000016,
    ),
    (
      3,
      2,
      0.6,
      [-0.03170490630638071, -0.59916174687316592],
      -0.73000000000000009,
    ),
    (1, 0, 1.0, [0.44513299994855293, -0.8954644673892993], 0.41000000000000003),
  ]
  let points = [[0.0, 0.4, -0.3, 0.7, -0.2], [0.2, 0.5, 0.0, -0.1, 0.8]]
  let center = [0.25, -0.5]
  let bmat = [
    [0.2, -0.1, 0.3, 0.5, 0.7, 0.4, -0.2],
    [-0.4, 0.9, 0.8, -0.6, 0.1, -0.2, 0.6],
  ]
  let zmat = [[0.5, -0.7, 0.3, 0.1, 0.9], [0.4, 0.6, -0.8, 0.2, -0.5]]
  for (idz, replacement, radius, expected, alpha) in cases {
    let result = @nlopt_newuoa.unbounded_geometry_step(
      points, center, bmat, zmat, idz, replacement, radius,
    )
    assert_true((result.alpha - alpha).abs() < 1.0e-12)
    for i in 0..<2 {
      assert_true((result.step[i] - expected[i]).abs() < 1.0e-12)
    }
  }
}

///|
test "NEWUOA geometry rejects zero initial direction" {
  try
    @nlopt_newuoa.unbounded_geometry_step(
      [[0.0, 1.0, -1.0]],
      [0.0],
      [[0.0, 0.0, 0.0, 0.0]],
      [[1.0, 0.0, 0.0]],
      1,
      0,
      1.0,
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected degenerate direction")
  }
}
