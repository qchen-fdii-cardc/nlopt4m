///|
test "BOBYQA trust region matches pinned C cases" {
  let expected = [
    [
      0.5, 0.5, 5.5511151231257827e-17, -8.3266726846886741e-17, 0.0, 0.0, 0.5, 2.1176470588235294,
    ],
    [
      0.16626698926407013, 0.24971040883603862, -0.66746602147185974, -1.0011583646558455,
      0.0, 0.0, 0.089999999999999969, 0.0,
    ],
    [0.1, 0.5, -0.8, 0.0, 1.0, 0.0, 0.26000000000000001, 4.0],
    [
      0.93527348905039664, 0.35392584064955995, -1.6875254005957045, -0.63745687636560255,
      0.0, 0.0, 1.0000000000000002, 0.0,
    ],
    [
      0.26832815729997472, 0.53665631459994945, -0.060851449450088468, -0.12170289890017694,
      0.0, 0.0, 0.35999999999999988, 0.0,
    ],
    [-2.0, 0.5, 1.0, 0.0, -1.0, 0.0, 0.25, 4.0],
    [0.6, 0.8, -1.04, 0.02, 1.0, 0.0, 1.0, 0.0],
    [
      0.9797958971132712, 0.2, -1.8397958971132713, -0.91414287202071021, 0.0, 1.0,
      1.0, 0.0,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    [0.0, 0.5, -1.0, 0.0, 1.0, 0.0, 0.25, 4.0],
  ]
  for case in 0..<expected.length() {
    let model : @nlopt_bobyqa.TrustRegionModel = {
      points: [[0.0, 1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 1.0, 0.0, -1.0]],
      point: [if case == 5 { -2.0 } else { 0.0 }, 0.0],
      gradient: [
        if case == 5 {
          1.0
        } else if case == 8 {
          0.0
        } else {
          -1.0
        },
        if case == 8 {
          0.0
        } else {
          -2.0
        },
      ],
      hessian: if case == 3 || case == 6 || case == 7 {
        [-1.0, 0.7, 2.0]
      } else {
        [2.0, 0.0, 4.0]
      },
      implicit_hessian: if case == 4 {
        [0.0, 1.5, -0.5, 0.0, 0.0]
      } else {
        [0.0, 0.0, 0.0, 0.0, 0.0]
      },
      lower: [if case == 9 { 0.0 } else { -2.0 }, -2.0],
      upper: [
        if case == 2 {
          0.1
        } else if case == 6 {
          0.6
        } else if case == 9 {
          0.0
        } else {
          2.0
        },
        if case == 7 {
          0.2
        } else {
          2.0
        },
      ],
      radius: if case == 1 {
        0.3
      } else if case == 2 {
        2.0
      } else if case == 4 {
        0.6
      } else {
        1.0
      },
    }
    let result = @nlopt_bobyqa.trust_region_step(model)
    let actual = [
      result.point[0],
      result.point[1],
      result.gradient[0],
      result.gradient[1],
      result.active[0].to_double(),
      result.active[1].to_double(),
      result.squared_length,
      result.minimum_curvature,
    ]
    for i in 0..<actual.length() {
      if !actual[i].is_finite() ||
        (actual[i] - expected[case][i]).abs() > 1.0e-12 {
        fail("case \{case}, output \{i}: \{actual[i]}")
      }
    }
    assert_eq(result.step[0], result.point[0] - model.point[0])
    assert_eq(result.step[1], result.point[1] - model.point[1])
  }
}

///|
test "BOBYQA trust region rejects invalid shape and arithmetic overflow" {
  let bad_shape : @nlopt_bobyqa.TrustRegionModel = {
    points: [[0.0]],
    point: [0.0],
    gradient: [],
    hessian: [1.0],
    implicit_hessian: [0.0],
    lower: [-1.0],
    upper: [1.0],
    radius: 1.0,
  }
  try @nlopt_bobyqa.trust_region_step(bad_shape) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid shape error")
  }
  let overflow : @nlopt_bobyqa.TrustRegionModel = {
    ..bad_shape,
    gradient: [1.0],
    radius: 1.0e200,
  }
  try @nlopt_bobyqa.trust_region_step(overflow) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected numerical failure")
  }
}
