///|
test "NEWUOA initial interpolation models match pinned C" {
  let cases : Array[
    (Int32, Bool, Int32, Array[Double], Array[Double], Array[Double]),
  ] = [
    (
      5,
      false,
      0,
      [0.142, 0.152, 1.062, 1.192, 0.632],
      [-0.48, 1.84, 2.1],
      [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
    (
      7,
      false,
      0,
      [0.142, 0.152, 1.062, 1.192, 0.632, 0.222, 0.592],
      [-0.48, 0.84, 0.6],
      [2.0, 0.0, 4.0, 0.0, 0.0, 6.0],
    ),
    (
      10,
      false,
      7,
      [0.142, 0.152, 1.062, 1.192, 0.632, 0.222, 0.592, 0.132, 0.672, 0.602],
      [-0.48, 0.84, 0.6],
      [2.0, 0.4, 4.0, 0.0, 0.0, 6.0],
    ),
    (
      10,
      true,
      7,
      [0.142, 0.086, 0.39, 0.382, 0.278, 0.054, 0.142, -0.018, 0.054, 0.086],
      [-0.192, 0.336, 0.24],
      [0.32, 0.064, 0.64, 0.0, 0.0, 0.96],
    ),
  ]
  let expected_points = [
    [0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.5],
    [0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, -0.5, -0.5, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, -0.5, -0.5],
  ]
  let expected_zmat = [
    [
      -5.6568542494923806, 2.8284271247461903, 0.0, 0.0, 2.8284271247461903, 0.0,
      0.0, 0.0, 0.0, 0.0,
    ],
    [
      -5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 0.0, 2.8284271247461903,
      0.0, 0.0, 0.0, 0.0,
    ],
    [
      -5.6568542494923806, 0.0, 0.0, 2.8284271247461903, 0.0, 0.0, 2.8284271247461903,
      0.0, 0.0, 0.0,
    ],
    [4.0, -4.0, 0.0, 0.0, 0.0, -4.0, 0.0, 4.0, 0.0, 0.0],
    [4.0, 0.0, 0.0, 0.0, 0.0, -4.0, -4.0, 0.0, 4.0, 0.0],
    [4.0, -4.0, 0.0, 0.0, 0.0, 0.0, -4.0, 0.0, 0.0, 4.0],
  ]
  for (npt, bounded, best, values, gradient, hessian) in cases {
    let trace : Array[Array[Double]] = []
    let result = @nlopt_newuoa.initialize(
      [0.1, -0.2, 0.3],
      npt,
      0.5,
      if bounded {
        Some([-0.1, -0.4, 0.1])
      } else {
        None
      },
      if bounded {
        Some([0.3, 0.0, 0.5])
      } else {
        None
      },
      x => {
        trace.push(x.to_owned())
        (x[0] - 0.3) * (x[0] - 0.3) +
        2.0 * (x[1] + 0.4) * (x[1] + 0.4) +
        3.0 * (x[2] - 0.2) * (x[2] - 0.2) +
        0.4 * x[0] * x[1]
      },
    )
    assert_eq(result.best, best)
    assert_eq(result.base, [0.1, -0.2, 0.3])
    assert_eq(trace.length(), npt)
    for i in 0..<npt {
      assert_true((result.values[i] - values[i]).abs() < 1.0e-12)
      assert_eq(result.implicit_hessian[i], 0.0)
      for j in 0..<3 {
        assert_eq(result.points[j][i], expected_points[j][i])
      }
    }
    for i in 0..<3 {
      assert_true((result.gradient[i] - gradient[i]).abs() < 1.0e-12)
    }
    for i in 0..<6 {
      assert_true((result.hessian[i] - hessian[i]).abs() < 1.0e-12)
    }
    for j in 0..<(npt - 4) {
      for i in 0..<npt {
        assert_true((result.zmat[j][i] - expected_zmat[j][i]).abs() < 1.0e-12)
      }
    }
    if npt == 5 {
      assert_eq(result.bmat[0], [0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
      assert_eq(result.bmat[1], [-2.0, 0.0, 2.0, 0.0, 0.0, 0.0, -0.125, 0.0])
      assert_eq(result.bmat[2], [-2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, -0.125])
    } else {
      for j in 0..<3 {
        for i in 0..<(npt + 3) {
          let expected = if i == j + 1 {
            1.0
          } else if i == j + 4 {
            -1.0
          } else {
            0.0
          }
          assert_eq(result.bmat[j][i], expected)
        }
      }
    }
  }
}
