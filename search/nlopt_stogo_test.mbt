///|
test "NLopt StoGO public fixed dimensions and stops match C" {
  for randomized in [false, true] {
    for kind in 0..<4 {
      let lower = if kind == 3 {
        [0.8, 0.25]
      } else if kind == 2 {
        [-1.0, 0.25]
      } else {
        [-1.0, 0.0]
      }
      let upper = if kind == 3 {
        [0.8, 0.25]
      } else if kind == 2 {
        [1.0, 0.25]
      } else {
        [1.0, 2.0]
      }
      let initial = if kind >= 2 { [0.8, 0.25] } else { [0.8, 1.8] }
      let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
        let a = x[0] - 0.2
        let b = x[1] - 0.7
        (a * a + b * b, [2.0 * a, 2.0 * b])
      }
      let target = if kind == 0 {
        Some(1.0)
      } else if kind == 1 {
        Some(0.0)
      } else {
        None
      }
      let result = if randomized {
        @nlopt4m.nlopt_gd_stogo_rand(
          objective,
          initial,
          lower,
          upper,
          seed=42UL,
          max_evaluations=20,
          target_value?=target,
        )
      } else {
        @nlopt4m.nlopt_gd_stogo(
          objective,
          initial,
          lower,
          upper,
          max_evaluations=20,
          target_value?=target,
        )
      }
      let count = if kind == 0 { 3 } else if kind == 3 { 0 } else { 20 }
      assert_eq(result.evaluations, count)
      assert_eq(result.objective_calls, if kind == 3 { 1 } else { count })
      assert_true(
        (result.x[0] - (if kind == 3 { 0.8 } else { 0.2 })).abs() < 1.0e-12,
      )
      assert_true(
        (result.x[1] - (if kind >= 2 { 0.25 } else { 0.7 })).abs() < 1.0e-12,
      )
      assert_true(
        (result.value -
        (if kind == 3 { 0.5625 } else if kind == 2 { 0.2025 } else { 0.0 })).abs() <
        1.0e-12,
      )
      if kind == 0 {
        assert_true(result.termination is StopValue)
      } else if kind == 3 {
        assert_true(result.termination is FixedDomain)
      } else {
        assert_true(result.termination is EvaluationLimit)
      }
    }
  }
}
