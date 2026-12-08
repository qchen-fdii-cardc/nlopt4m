///|
test "NEWUOA Lagrange values match pinned C natural and synthetic states" {
  let points = [[0.0, 0.5, 0.0, -0.5, 0.0], [0.0, 0.0, 0.5, 0.0, -0.5]]
  let zmat = [
    [-5.6568542494923806, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0],
    [-5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 2.8284271247461903],
  ]
  for synthetic in [false, true] {
    let bmat = [
      [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
    ]
    if synthetic {
      bmat[0][5] = 0.4
      bmat[0][6] = -0.2
      bmat[1][5] = -0.2
      bmat[1][6] = 0.6
    }

    let result = @nlopt_newuoa.lagrange_values(
      points,
      if synthetic {
        [0.1, -0.15]
      } else {
        [0.0, 0.0]
      },
      bmat,
      zmat,
      if synthetic {
        2
      } else {
        1
      },
      if synthetic {
        1
      } else {
        0
      },
      if synthetic {
        [0.1, 0.2]
      } else {
        [0.2, -0.2]
      },
    )
    let expected_w = if synthetic {
      [0.0, 0.00375, -0.0025, 0.00375, -0.0025]
    } else {
      [0.0, 0.005, 0.005, 0.005, 0.005]
    }
    let expected_vlag = if synthetic {
      [0.2, 1.04, 0.16, -0.16, -0.24, 0.0, 0.1]
    } else {
      [0.68, 0.28, -0.12, -0.12, 0.28, 0.0, 0.0]
    }
    for i in 0..<5 {
      assert_true((result.w[i] - expected_w[i]).abs() < 1.0e-12)
    }
    for i in 0..<7 {
      assert_true((result.vlag[i] - expected_vlag[i]).abs() < 1.0e-12)
    }
    let expected_beta = if synthetic { -0.018475 } else { 0.0016 }
    assert_true((result.beta - expected_beta).abs() < 1.0e-12)
  }
}

///|
test "NEWUOA geometry uses requested radius for beta" {
  let result = @nlopt_newuoa.lagrange_values(
    [[0.0, 0.5, 0.0, -0.5, 0.0], [0.0, 0.0, 0.5, 0.0, -0.5]],
    [0.1, -0.15],
    [
      [0.0, 1.0, 0.0, -1.0, 0.0, 0.4, -0.2],
      [0.0, 0.0, 1.0, 0.0, -1.0, -0.2, 0.6],
    ],
    [
      [-5.6568542494923806, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0],
      [-5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 2.8284271247461903],
    ],
    2,
    1,
    [0.1, 0.2],
    squared_length=0.36,
  )
  assert_true((result.beta - 0.04275).abs() < 1.0e-12)
}
