///|
test "BOBYQA rescue setup matches pinned C with implicit curvature" {
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: {
      points: [
        [0.0, -0.5, 0.0, 0.5, 0.0, -0.5],
        [0.0, 0.0, 0.5, 0.0, -0.5, 0.5],
      ],
      point: [-0.5, 0.5],
      bmat: [Array::make(8, 0.0), Array::make(8, 0.0)],
      zmat: [Array::make(6, 0.0), Array::make(6, 0.0), Array::make(6, 0.0)],
      best: 5,
    },
    values: [0.41, 0.36, 0.11, 0.96, 1.71, -0.19],
    gradient: [0.1, -0.1],
    hessian: [2.0, 1.0, 4.0],
    implicit_hessian: [0.2, -0.1, 0.3, 0.0, -0.4, 0.05],
  }

  let setup = @nlopt_bobyqa.rescue_setup(
    model,
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    0.3,
  )
  assert_eq(setup.base, [-0.5, 0.5])
  assert_eq(setup.lower, [-1.5, -2.5])
  assert_eq(setup.upper, [2.5, 1.5])
  assert_eq(setup.first_steps, [0.3, 0.3])
  assert_eq(setup.second_steps, [-0.3, -0.3])
  assert_eq(setup.identifiers, [
    Cross(0, 1),
    First(0),
    First(1),
    Second(0),
    Second(1),
    Original,
  ])
  assert_eq(setup.distances, [0.5, 0.25, 0.25, 1.25, 1.25, 0.0])
  assert_eq(setup.distance_increment, 1.25)
  assert_eq(setup.model.interpolation.points, [
    [0.5, 0.0, 0.5, 1.0, 0.5, 0.0],
    [-0.5, -0.5, 0.0, -0.5, -1.0, 0.0],
  ])
  let expected_hessian = [1.9625, 0.8375, 4.3625]
  let expected_bmat = [
    [0.0, 1.6666666666666667, 0.0, -1.6666666666666667, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.6666666666666667, 0.0, -1.6666666666666667, 0.0, 0.0, 0.0],
  ]
  let expected_zmat = [
    [
      0.0, -7.8567420131838617, 0.0, -7.8567420131838617, 0.0, 15.713484026367725,
    ],
    [
      0.0, 0.0, -7.8567420131838617, 0.0, -7.8567420131838617, 15.713484026367725,
    ],
    [
      11.111111111111111, -11.111111111111111, -11.111111111111111, 0.0, 0.0, 11.111111111111111,
    ],
  ]
  for j in 0..<3 {
    assert_true((setup.model.hessian[j] - expected_hessian[j]).abs() < 1.0e-12)
    for k in 0..<6 {
      assert_true(
        (setup.model.interpolation.zmat[j][k] - expected_zmat[j][k]).abs() <
        1.0e-12,
      )
    }
  }
  for j in 0..<2 {
    for k in 0..<8 {
      assert_true(
        (setup.model.interpolation.bmat[j][k] - expected_bmat[j][k]).abs() <
        1.0e-12,
      )
    }
  }
  assert_eq(model.interpolation.point, [-0.5, 0.5])
  assert_eq(model.hessian, [2.0, 1.0, 4.0])
}

///|
test "BOBYQA rescue geometry handles an active bound and few points" {
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: {
      points: [[0.0, -0.2, 0.0, -0.4], [0.0, 0.0, 0.2, 0.0]],
      point: [0.0, 0.0],
      bmat: [Array::make(6, 0.0), Array::make(6, 0.0)],
      zmat: [Array::make(4, 0.0)],
      best: 0,
    },
    values: [0.0, 1.0, 1.0, 1.0],
    gradient: [0.0, 0.0],
    hessian: [0.0, 0.0, 0.0],
    implicit_hessian: [0.0, 0.0, 0.0, 0.0],
  }
  let setup = @nlopt_bobyqa.rescue_setup(
    model,
    [0.0, 0.0],
    [-1.0, -0.1],
    [0.0, 1.0],
    0.3,
  )
  assert_eq(setup.first_steps, [-0.3, 0.3])
  assert_eq(setup.second_steps, [-0.15, 0.15])
  assert_eq(setup.identifiers, [Original, First(0), First(1), Second(0)])
  let bmat = setup.model.interpolation.bmat
  let zmat = setup.model.interpolation.zmat
  let expected_bmat = [
    [10.0, 10.0 / 3.0, 0.0, -40.0 / 3.0, 0.0, 0.0],
    [-10.0 / 3.0, 0.0, 10.0 / 3.0, 0.0, 0.0, -0.045],
  ]
  let z = 2.0.sqrt() / 0.045
  let expected_zmat = [z, z, 0.0, -2.0 * z]
  for j in 0..<2 {
    for k in 0..<6 {
      assert_true((bmat[j][k] - expected_bmat[j][k]).abs() < 1.0e-12)
    }
  }
  for k in 0..<4 {
    assert_true((zmat[0][k] - expected_zmat[k]).abs() < 1.0e-12)
  }
}
