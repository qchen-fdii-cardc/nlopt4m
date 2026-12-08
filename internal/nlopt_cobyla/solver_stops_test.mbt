///|
test "COBYLA core matches pinned evaluation and tolerance stops" {
  let stops = [
    @nlopt_cobyla.SolverStop::EvaluationLimit,
    @nlopt_cobyla.SolverStop::EvaluationLimit,
    @nlopt_cobyla.SolverStop::ParameterTolerance,
    @nlopt_cobyla.SolverStop::StopValue,
    @nlopt_cobyla.SolverStop::FunctionTolerance,
    @nlopt_cobyla.SolverStop::ParameterTolerance,
  ]
  let calls = [1, 2, 49, 6, 40, 27]
  let points = [
    [1.0, 0.5],
    [1.0, 0.5],
    [0.24999552082855891, -0.49999913125958906],
    [0.34999999999999998, -0.14999999999999983],
    [0.24997925557682554, -0.49996572316933635],
    [0.3500000127368102, -0.15000098312959342],
  ]
  for case in 0..<6 {
    let relative = if case == 5 { 1.0e-5 } else { 0.0 }
    let absolute = if case == 2 { [1.0e-5, 1.0e-5] } else { [0.0, 0.0] }
    let initial = @nlopt_cobyla.initial_simplex(
      [1.0, 0.5],
      [-1.0, -2.0],
      [2.0, 1.0],
      [0.5, 0.25],
      relative,
      absolute,
    )
    let constrained = case == 3 || case == 5
    let tolerances = if constrained {
      [1.0e-8, 1.0e-8, 1.0e-8, 0.0, 0.0, 0.0, 0.0]
    } else {
      [0.0, 0.0, 0.0, 0.0]
    }
    let target = if case == 3 { Some(0.5) } else { None }
    let ftol : @common.Tolerance? = if case == 4 {
      Some({ absolute: 1.0e-6, relative: 0.0, })
    } else {
      None
    }
    let budget = if case == 0 { 1 } else if case == 1 { 2 } else { 500 }
    let best_value = Ref(1.0 / 0.0)
    let best_point = Ref([0.0, 0.0])
    let result = @nlopt_cobyla.solve(
      initial,
      x => {
        let y = x[1] * 0.5
        let f = (x[0] - 0.25) * (x[0] - 0.25) + 3.0 * (y + 0.5) * (y + 0.5)
        if !constrained && f < best_value.val {
          best_value.val = f
          best_point.val = [x[0], y]
        }
        let values = if constrained {
          let equality = x[0] - y - 0.5
          [x[0] + y - 0.2, equality, -equality]
        } else {
          []
        }
        values.push(x[0] + 1.0)
        values.push(2.0 - x[0])
        values.push(x[1] + 4.0)
        values.push(2.0 - x[1])
        values.push(f)
        values
      },
      tolerances,
      budget,
      2000,
      target,
      ftol,
    )
    if result.stop != stops[case] || result.evaluations != calls[case] {
      fail(
        "case \{case}: \{Repr(result.stop)} after \{result.evaluations} evaluations",
      )
    }
    let point = if constrained {
      [result.point[0], result.point[1] * 0.5]
    } else {
      best_point.val
    }
    if (point[0] - points[case][0]).abs() >= 1.0e-10 ||
      (point[1] - points[case][1]).abs() >= 1.0e-10 {
      fail("case \{case}: point \{Repr(point)}")
    }
  }
}
