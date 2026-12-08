///|
test "NEWUOA bounded trust region matches pinned C MMA cases" {
  let cases : Array[(Double, Int32, Array[Double], Double)] = [
    (
      0.6,
      0,
      [0.21159414244923949, -0.094640675202105784, 0.55341766203029075],
      0.0,
    ),
    (
      3.0,
      0,
      [0.45626654662041438, -0.20746996675042156, 1.2220109409161599],
      1.5761672156007862,
    ),
    (
      0.6,
      1,
      [0.39141323588628202, -0.13342468031135479, 0.15000000000000002],
      1.8810405771218803,
    ),
    (0.6, 2, [0.20765968188444336, 0.0, 0.56291869808128814], 0.0),
    (0.6, 3, [0.0, 0.0, 0.0], 1.0e16),
  ]
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [
      [0.0, 0.4, -0.3, 0.7],
      [0.2, 0.5, 0.0, -0.1],
      [-0.4, 0.1, 0.3, 0.6],
    ],
    center: [0.25, -0.5, 0.75],
    gradient: [-1.0, 2.0, -3.0],
    hessian: [2.0, 0.5, 4.0, -0.2, 0.3, 1.5],
    implicit_hessian: [0.2, -0.4, 0.1, 0.3],
  }

  for (radius, mode, expected, curvature) in cases {
    let lower = [-2.0, -2.0, -2.0]
    let upper = [2.0, 2.0, 2.0]
    if mode == 1 {
      upper[2] = 0.9
    } else if mode == 2 {
      lower[1] = -0.5
      upper[1] = -0.5
    } else if mode == 3 {
      for i in 0..<3 {
        lower[i] = model.center[i]
        upper[i] = model.center[i]
      }
    }

    let result = @nlopt_newuoa.bounded_trust_region(
      model,
      radius,
      [0.0, 0.0, 0.0],
      lower,
      upper,
    )
    for i in 0..<3 {
      assert_true((result.step[i] - expected[i]).abs() < 1.0e-8)
    }
    assert_true((result.minimum_curvature - curvature).abs() < 1.0e-8)
    assert_true(result.mma_stop is ParameterTolerance)
  }
}
