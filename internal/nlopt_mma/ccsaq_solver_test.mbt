///|
test "NLopt CCSAQ default iterations match pinned C" {
  let constrained_trace = [
    [0.0, 0.0],
    [0.48998886041406325, 1.4966629534713545],
    [0.42513473561666903, 0.66239202324692636],
    [0.79570914462486353, 0.20858167566018088],
    [0.44334695461566376, 0.55679657018442719],
    [0.48759647625223074, 0.51241023528784158],
    [0.44935611524510594, 0.55064401366409255],
    [0.45778954418115825, 0.54221047631790187],
    [0.45020019058163258, 0.54979980190625111],
    [0.45001819755450956, 0.54998179834896688],
  ]
  let unconstrained_trace = [
    [0.0, 0.0],
    [0.8, 1.6],
    [0.090909090909090912, 0.18181818181818182],
    [0.1735537190082645, 0.34710743801652899],
    [0.099173553719008267, 0.19834710743801653],
  ]
  let expected_calls = [40, 40, 15, 15, 5]
  let expected_points = [
    [0.1, 0.2],
    [0.44999948634450454, 0.55000050940605483],
    [0.45001819755450956, 0.54998179834896688],
    [0.45001819755450956, 0.54998179834896688],
    [0.44334695461566376, 0.55679657018442719],
  ]
  let expected_stops : Array[@nlopt_mma.UnconstrainedStop] = [
    EvaluationLimit,
    EvaluationLimit,
    FunctionTolerance,
    ParameterTolerance,
    StopValue,
  ]
  for case in 0..<5 {
    let trace : Array[Array[Double]] = []
    let (point, evaluations, stop) = if case == 0 {
      let result = @nlopt_mma.unconstrained_minimize(
        [0.0, 0.0],
        [-2.0, -2.0],
        [2.0, 2.0],
        x => {
          trace.push(x.to_owned())
          let a = x[0] - 0.1
          let b = x[1] - 0.2
          (a * a + b * b, [2.0 * a, 2.0 * b])
        },
        max_evaluations=40,
        quadratic=true,
      )
      (result.point, result.evaluations, result.stop)
    } else {
      let result = @nlopt_mma.constrained_minimize(
        [0.0, 0.0],
        [-2.0, -2.0],
        [2.0, 2.0],
        [1.0e-8, 1.0e-8],
        x => {
          trace.push(x.to_owned())
          let a = x[0] - 0.1
          let b = x[1] - 0.2
          {
            objective: a * a + b * b,
            gradient: [2.0 * a, 2.0 * b],
            constraints: [1.0 - x[0] - x[1], x[0] - 0.8],
            constraint_gradients: [[-1.0, -1.0], [1.0, 0.0]],
          }
        },
        max_evaluations=40,
        ftol_relative=if case == 2 { 1.0e-8 } else { 0.0 },
        xtol_absolute?=if case == 3 { Some([1.0e-6, 1.0e-6]) } else { None },
        stop_value?=if case == 4 { Some(0.26) } else { None },
        quadratic=true,
      )
      (result.point, result.evaluations, result.stop)
    }
    assert_eq(evaluations, expected_calls[case])
    assert_eq(stop, expected_stops[case])
    for j in 0..<2 {
      assert_true((point[j] - expected_points[case][j]).abs() < 1.0e-9)
    }
    let expected = if case == 0 {
      unconstrained_trace
    } else {
      constrained_trace
    }
    let count = trace.length().min(expected.length())
    for i in 0..<count {
      for j in 0..<2 {
        assert_true((trace[i][j] - expected[i][j]).abs() < 1.0e-9)
      }
    }
  }
}
