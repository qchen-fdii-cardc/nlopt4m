///|
test "BOBYQA alternative geometry moves match pinned C in three dimensions" {
  let lower = [-2.0, -2.0, -2.0]
  let upper = [2.0, 2.0, 2.0]
  let initial = @nlopt_bobyqa.adjust_initial([0.0, 0.0, 0.0], lower, upper, 0.5)
  let model = @nlopt_bobyqa.preliminary_model(
    initial,
    lower,
    upper,
    0.5,
    10,
    x => {
      x[0] * x[0] +
      2.0 * x[1] * x[1] +
      3.0 * x[2] * x[2] +
      x[0] * x[1] +
      0.5 * x[0] * x[2] -
      x[1] * x[2]
    },
    max_evaluations=20,
  )
  let expected = [
    [0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 40.0, 1.0],
    [-1.2, 0.0, 0.0, -1.2, 0.0, 0.0, 8.0000000000000018, 16.6464],
    [-0.35355339059327373, 0.0, -0.35355339059327373, 0.0, 0.0, 0.0, 16.0, 0.0],
  ]
  for case in 0..<3 {
    let result = @nlopt_bobyqa.alternative_move({
      points: model.points,
      point: [0.0, 0.0, 0.0],
      bmat: model.bmat,
      zmat: model.zmat,
      lower,
      upper,
      best: model.best,
      replacement: if case == 0 {
        1
      } else if case == 1 {
        4
      } else {
        9
      },
      radius: if case == 1 {
        1.2
      } else {
        0.5
      },
    })
    for i in 0..<3 {
      assert_true((result.point[i] - expected[case][i]).abs() < 1.0e-12)
    }
    assert_true((result.alpha - expected[case][6]).abs() < 1.0e-12)
    assert_true((result.cauchy - expected[case][7]).abs() < 1.0e-12)
    if expected[case][7] > 0.0 {
      guard result.cauchy_point is Some(point) else {
        fail("missing Cauchy point")
      }
      for i in 0..<3 {
        assert_true((point[i] - expected[case][i + 3]).abs() < 1.0e-12)
      }
    } else {
      assert_true(result.cauchy_point is None)
    }
  }
}
