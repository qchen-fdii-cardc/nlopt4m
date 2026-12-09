///|
test "AUGLAG_EQ COBYLA passes inequalities to the local solver" {
  for equal in [false, true] {
    for budget in [1, 80] {
      let trace : Array[Array[Double]] = []
      let result = @search.nlopt_auglag_eq(
        x => {
          trace.push(x.to_owned())
          {
            value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
            equalities: if equal {
              [x[1] - 0.25]
            } else {
              []
            },
            inequalities: [x[0] - 1.4],
          }
        },
        [0.8, 1.8],
        [-2.0, -2.0],
        [2.0, 2.0],
        equality_count=if equal { 1 } else { 0 },
        inequality_count=1,
        constraint_tolerance=1.0e-8,
        local_solver=Cobyla,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=budget,
      )
      let (count, x, y) = if equal && budget == 1 {
        (29, 1.4, 0.24000000000000035)
      } else if equal {
        (80, 1.4, 0.24000000000000035)
      } else if budget == 1 {
        (2, 0.8, 1.8)
      } else {
        (28, 1.4, 0.24000000000000035)
      }
      assert_eq(result.evaluations, count)
      assert_eq(trace.length(), count)
      assert_true((result.x[0] - x).abs() < 1.0e-10)
      assert_true((result.x[1] - y).abs() < 1.0e-10)
      if !equal {
        assert_true(result.feasible)
        assert_eq(result.penalty, 0.0)
      }
      if equal || budget == 80 {
        assert_true((trace[5][0] - 1.4).abs() < 1.0e-10)
        let expected_y = if equal { 1.53 } else { 1.38 }
        assert_true((trace[5][1] - expected_y).abs() < 1.0e-10)
      }
      if !equal && budget == 80 {
        assert_true(result.termination is FunctionTolerance)
      } else {
        assert_true(result.termination is EvaluationLimit)
      }
    }
  }
}
