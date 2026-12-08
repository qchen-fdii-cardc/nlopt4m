///|
test "NEWUOA bounded geometry matches pinned C MMA cases" {
  let cases : Array[(Int32, Int32, Int32, Array[Double], Double)] = [
    (1, 2, 0, [-0.39963986203617008, -0.44753545866178435], 0.73000000000000009),
    (2, 2, 0, [-0.2472734918898975, -0.54667707863879478], 0.55000000000000016),
    (3, 2, 1, [-0.5656854266983109, -0.19999999999999996], -0.73000000000000009),
    (1, 0, 2, [0.0, -0.59999999999999998], 0.41000000000000003),
  ]
  let points = [[0.0, 0.4, -0.3, 0.7, -0.2], [0.2, 0.5, 0.0, -0.1, 0.8]]
  let center = [0.25, -0.5]
  let bmat = [
    [0.2, -0.1, 0.3, 0.5, 0.7, 0.4, -0.2],
    [-0.4, 0.9, 0.8, -0.6, 0.1, -0.2, 0.6],
  ]
  let zmat = [[0.5, -0.7, 0.3, 0.1, 0.9], [0.4, 0.6, -0.8, 0.2, -0.5]]
  for (idz, replacement, mode, expected, alpha) in cases {
    let lower = [-2.0, -2.0]
    let upper = [2.0, 2.0]
    if mode == 1 {
      lower[1] = -0.7
    } else if mode == 2 {
      lower[0] = center[0]
      upper[0] = center[0]
    }
    let result = @nlopt_newuoa.bounded_geometry_step(
      points,
      center,
      bmat,
      zmat,
      idz,
      replacement,
      0.6,
      [0.0, 0.0],
      lower,
      upper,
    )
    assert_true((result.alpha - alpha).abs() < 1.0e-12)
    for i in 0..<2 {
      assert_true((result.step[i] - expected[i]).abs() < 1.0e-8)
    }
    assert_true(result.mma_stop is ParameterTolerance)
  }
}
