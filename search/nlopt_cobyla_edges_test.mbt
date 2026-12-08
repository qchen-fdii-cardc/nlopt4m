///|
test "NLopt COBYLA matches pinned negative steps, fixed and unbounded axes" {
  let expected : Array[Array[Array[Double]]] = [
    [
      [1.0, 0.5],
      [1.5, 0.5],
      [1.0, 0.25],
      [0.69697839236857184, 0.051142069991875316],
      [0.6377247448283061, -0.19709622542866106],
      [0.18676561514859263, -0.30507291661536506],
    ],
    [[1.0, 0.5], [1.5, 0.5], [0.5, 0.5], [0.0, 0.5], [0.25, 0.5], [0.0, 0.5]],
    [
      [1.0, 0.5],
      [1.5, 0.5],
      [1.0, 0.75],
      [0.7450988048491336, 0.28492711659145642],
      [0.41126595299973506, 0.098811811588013998],
      [-0.082945134594565428, 0.13674399086517472],
    ],
  ]
  let final_points = [
    [0.26607334017642159, -0.48391584187776354],
    [0.25, 0.5],
    [0.19620158527488482, -0.50585884381436286],
  ]
  let values = [0.0010344526919302836, 3.0, 0.0029972475794587832]
  for case in 0..<3 {
    let infinity = 1.0 / 0.0
    let lower = if case == 2 {
      [-infinity, -infinity]
    } else if case == 1 {
      [-1.0, 0.5]
    } else {
      [-1.0, -2.0]
    }
    let upper = if case == 2 {
      [infinity, infinity]
    } else if case == 1 {
      [2.0, 0.5]
    } else {
      [2.0, 1.0]
    }
    let points : Array[Array[Double]] = []
    let result = @search.nlopt_ln_cobyla(
      x => {
        points.push(x.to_owned())
        {
          value: (x[0] - 0.25) * (x[0] - 0.25) +
          3.0 * (x[1] + 0.5) * (x[1] + 0.5),
          equalities: [],
          inequalities: [],
        }
      },
      [1.0, 0.5],
      lower,
      upper,
      [if case == 0 { -0.5 } else { 0.5 }, 0.25],
      equality_count=0,
      inequality_count=0,
      max_evaluations=15,
    )
    assert_eq(
      result.termination,
      @search.NloptCobylaTermination::EvaluationLimit,
    )
    assert_eq(result.evaluations, 15)
    for i in 0..<6 {
      for j in 0..<2 {
        if (points[i][j] - expected[case][i][j]).abs() > 1.0e-11 {
          fail("case \{case}, point \{i}: \{Repr(points[i])}")
        }
      }
    }
    assert_true((result.x[0] - final_points[case][0]).abs() < 1.0e-11)
    assert_true((result.x[1] - final_points[case][1]).abs() < 1.0e-11)
    assert_true((result.value - values[case]).abs() < 1.0e-11)
  }
}
