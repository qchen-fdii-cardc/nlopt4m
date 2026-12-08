///|
test "NEWUOA model replacement matches pinned C states" {
  for synthetic in [false, true] {
    let points = [[0.0, 0.5, 0.0, -0.5, 0.0], [0.0, 0.0, 0.5, 0.0, -0.5]]
    let values = [0.114, 0.134, 1.029, 0.594, 0.199]
    let implicit_hessian = [0.0, 0.0, 0.0, 0.0, 0.0]
    if synthetic {
      implicit_hessian[2] = 0.7
    }
    let model : @nlopt_newuoa.QuadraticModel = {
      points,
      center: [0.23, -0.2075],
      gradient: [-0.46, 0.83],
      hessian: [2.0, 0.0, 4.0],
      implicit_hessian,
    }
    let bmat = [
      [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
    ]
    let zmat = [
      [
        11.036394982993304, -5.4061091049506258, -0.36040727366337499, -0.32936741277370629,
        -4.9405111916055962,
      ],
      [0.0, 2.0, -2.0, 2.0, -2.0],
    ]
    let result = @nlopt_newuoa.replace_model_point(
      model,
      values,
      bmat,
      zmat,
      if synthetic {
        2
      } else {
        1
      },
      if synthetic {
        2
      } else {
        0
      },
      if synthetic {
        [-0.3, 0.4]
      } else {
        [0.23, -0.2075]
      },
      if synthetic {
        1.25
      } else {
        -0.03933
      },
      if synthetic {
        0.125
      } else {
        -0.014317500000000011
      },
    )
    let expected_pq = if synthetic {
      [
        0.49719962836159581, -0.74355013045525065, 0.48376332463631688, -0.51483830140891662,
        0.27742547886625457,
      ]
    } else {
      [
        -1.7439003386040111, 0.85423868148805848, 0.056949245432537224, 0.05204452573021344,
        0.7806678859532018,
      ]
    }
    let k = if synthetic { 2 } else { 0 }
    for i in 0..<5 {
      assert_true((result.implicit_hessian[i] - expected_pq[i]).abs() < 1.0e-12)
      if i != k {
        assert_eq(result.values[i], values[i])
        assert_eq(result.points[0][i], points[0][i])
        assert_eq(result.points[1][i], points[1][i])
      }
    }
    assert_eq(result.gradient[0], -0.46)
    assert_eq(result.hessian[0], 2.0)
    assert_eq(result.hessian[1], 0.0)
    let expected_gradient = if synthetic { 0.955 } else { 0.83 }
    let expected_hessian = if synthetic { 4.175 } else { 4.0 }
    assert_true((result.gradient[1] - expected_gradient).abs() < 1.0e-12)
    assert_true((result.hessian[2] - expected_hessian).abs() < 1.0e-12)
    assert_eq(result.points[0][k], if synthetic { -0.3 } else { 0.23 })
    assert_eq(result.points[1][k], if synthetic { 0.4 } else { -0.2075 })
    assert_eq(result.values[k], if synthetic { 1.25 } else { -0.03933 })
    assert_eq(points[0][k], 0.0)
    assert_eq(values[k], if synthetic { 1.029 } else { 0.114 })
  }
}
