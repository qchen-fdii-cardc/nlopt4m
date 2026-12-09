///|
test "StoGO local paths match pinned C++" {
  let traces = [
    [
      [0.0, 0.0],
      [0.85749292571254432, -0.51449575542752657],
      [0.57166195047502955, -0.34299717028501775],
      [0.5, -0.29999999999999993],
    ],
    [
      [0.0, 0.0],
      [0.20395425411200108, -0.97898041973760508],
      [0.067984751370667021, -0.32632680657920171],
      [0.384270933125685, -0.22109296058874667],
      [0.5707462084030972, -0.32657895841264073],
      [0.49972214866788667, -0.30006139725261038],
      [0.50000364305585099, -0.29999878031479393],
    ],
    [
      [0.0, 0.0],
      [0.042874646285627219, -0.02572478777137633],
      [0.12862393885688167, -0.077174363314128983],
    ],
  ]
  let domain : @nlopt_stogo.Box = {
    lower: [-2.0, -2.0],
    upper: [2.0, 2.0],
    trials: [],
  }

  for case_index in 0..<4 {
    let box : @nlopt_stogo.Box = if case_index == 2 {
      { ..domain, upper: [0.1, 2.0], }
    } else {
      domain
    }
    let points : Array[Array[Double]] = []
    let weight = if case_index == 1 { 8.0 } else { 1.0 }
    let result = @nlopt_stogo.local_search(
      x => {
        points.push(x.to_owned())
        let a = x[0] - 0.5
        let b = x[1] + 0.3
        (a * a + weight * b * b, [2.0 * a, 2.0 * weight * b])
      },
      box,
      domain,
      { x: [0.0, 0.0], value: 1.7976931348623157e308, },
      0.0,
      remaining_evaluations=if case_index == 3 { 2 } else { 100 },
    )
    let trace = traces[if case_index == 3 { 0 } else { case_index }]
    let count = if case_index == 3 { 2 } else { trace.length() }
    assert_eq(result.evaluations, count)
    assert_eq(points.length(), count)
    for i in 0..<count {
      for j in 0..<2 {
        assert_true((points[i][j] - trace[i][j]).abs() < 1.0e-12)
      }
    }
    if case_index == 2 {
      assert_true(result.status is Outside)
      assert_eq(result.trial.value, 1.7976931348623157e308)
    } else if case_index == 3 {
      assert_true(result.status is EvaluationLimit)
      assert_eq(result.trial.x, [0.0, 0.0])
      assert_eq(result.max_gradient, 0.0)
    } else {
      assert_true(result.status is New)
      assert_true((result.trial.x[0] - trace[count - 1][0]).abs() < 1.0e-12)
      assert_true((result.trial.x[1] - trace[count - 1][1]).abs() < 1.0e-12)
      assert_eq(result.max_gradient, if case_index == 1 { 4.8 } else { 1.0 })
    }
  }
}
