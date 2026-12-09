///|
test "AUGLAG COBYLA matches constrained and unconstrained reference" {
  for constrained in [false, true] {
    for budget in [1, 80] {
      let trace : Array[Array[Double]] = []
      let result = @search.nlopt_auglag(
        x => {
          trace.push(x.to_owned())
          {
            value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
            equalities: if constrained {
              [x[1] - 0.25]
            } else {
              []
            },
            inequalities: if constrained {
              [x[0] - 0.4]
            } else {
              []
            },
          }
        },
        [0.8, 1.8],
        [-2.0, -2.0],
        [2.0, 2.0],
        equality_count=if constrained { 1 } else { 0 },
        inequality_count=if constrained { 1 } else { 0 },
        constraint_tolerance=1.0e-8,
        local_solver=Cobyla,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=budget,
      )
      let (count, x, y) = if constrained && budget == 1 {
        (50, 0.97707189490476032, 0.40239952855663047)
      } else if constrained {
        (81, 1.0042233028448844, 0.24903436711649307)
      } else if budget == 1 {
        (2, 0.8, 1.8)
      } else {
        (81, 1.0135896300063565, 0.48761166866611239)
      }
      assert_eq(result.evaluations, count)
      assert_eq(trace.length(), count)
      assert_true(result.termination is EvaluationLimit)
      assert_true((result.x[0] - x).abs() < 1.0e-10)
      assert_true((result.x[1] - y).abs() < 1.0e-10)
      if constrained {
        assert_true((trace[5][0] - -0.7179390273349141).abs() < 1.0e-10)
        assert_true((trace[5][1] - 1.6835899686589306).abs() < 1.0e-10)
      }
    }
  }
}
