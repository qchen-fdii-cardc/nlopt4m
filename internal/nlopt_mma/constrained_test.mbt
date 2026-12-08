///|
test "MMA constrained first trial matches pinned C" {
  let trace : Array[Double] = []
  let result = @nlopt_mma.constrained_minimize(
    [0.0],
    [-2.0],
    [2.0],
    [0.0],
    x => {
      trace.push(x[0])
      {
        objective: x[0] * x[0],
        gradient: [2.0 * x[0]],
        constraints: [1.0 - x[0]],
        constraint_gradients: [[-1.0]],
      }
    },
    max_evaluations=2,
  )
  assert_eq(result.evaluations, 2)
  assert_eq(result.stop, EvaluationLimit)
  assert_true((trace[1] - 1.0).abs() < 1.0e-12)
  assert_true((result.point[0] - 1.0).abs() < 1.0e-12)
}

///|
test "MMA multiple constraints match pinned C selected trajectory" {
  let expected_trace = [
    [0.0, 0.0],
    [0.48229238952752806, 0.91831983143847451],
    [0.96458477905505613, 1.836639662876949],
    [1.0893382862227472, 2.0],
    [1.2309392736097799, 2.0],
    [1.2309392736097799, 2.0],
    [1.2309392736097799, 2.0],
    [1.3827551893697367, 2.0],
    [1.3827551893697367, 2.0],
    [1.3827551893697367, 2.0],
  ]
  let expected_calls = [12, 22, 22, 200]
  let expected_stops : Array[@nlopt_mma.UnconstrainedStop] = [
    EvaluationLimit,
    FunctionTolerance,
    ParameterTolerance,
    EvaluationLimit,
  ]
  for case in 0..<4 {
    let trace : Array[Array[Double]] = []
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
      max_evaluations=if case == 0 { 12 } else { 200 },
      ftol_relative=if case == 1 { 1.0e-8 } else { 0.0 },
      xtol_absolute?=if case == 2 { Some([1.0e-6, 1.0e-6]) } else { None },
      stop_value?=if case == 3 { Some(0.246) } else { None },
    )
    assert_eq(result.evaluations, expected_calls[case])
    assert_eq(result.stop, expected_stops[case])
    for j in 0..<2 {
      assert_true((result.point[j] - expected_trace[1][j]).abs() < 1.0e-12)
    }
    for i in 0..<expected_trace.length() {
      for j in 0..<2 {
        assert_true((trace[i][j] - expected_trace[i][j]).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "MMA feasible start and inactive NaN constraint match pinned C" {
  let trace : Array[Double] = []
  let nan = 0.0 / 0.0
  let result = @nlopt_mma.constrained_minimize(
    [1.5],
    [0.0],
    [2.0],
    [1.0e-6, 1.0e-6],
    x => {
      trace.push(x[0])
      let a = x[0] - 0.1
      {
        objective: a * a,
        gradient: [2.0 * a],
        constraints: [1.0 - x[0] * x[0], nan],
        constraint_gradients: [[-2.0 * x[0]], [nan]],
      }
    },
    max_evaluations=20,
  )
  let expected = [
    1.5, 1.2133935145027985, 1.0508651673076734, 1.0032059001282494, 1.0000122209926221,
    0.999999995747756,
  ]
  assert_eq(result.evaluations, 20)
  assert_eq(result.stop, EvaluationLimit)
  assert_true((result.point[0] - 0.999999995747756).abs() < 1.0e-10)
  for i in 0..<expected.length() {
    assert_true((trace[i] - expected[i]).abs() < 1.0e-10)
  }
}
