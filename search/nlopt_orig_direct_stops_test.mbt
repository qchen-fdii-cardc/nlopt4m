///|
test "original DIRECT target and rectangle stops match pinned C" {
  for locally_biased in [false, true] {
    let objective : (ArrayView[Double]) -> Double raise = x => {
      (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
    }
    for scenario in 0..<6 {
      let target = if scenario == 1 {
        Some(0.0460493827160494)
      } else if scenario == 0 || scenario == 4 {
        Some(1.0)
      } else {
        None
      }
      let step = if scenario == 2 || scenario >= 4 { 0.2 } else { 0.0 }
      let sigma = if scenario == 3 { 0.001 } else { 0.0 }
      let budget = if scenario == 0 || scenario == 5 { 1 } else { 100 }
      let result = if locally_biased {
        @nlopt4m.nlopt_gn_orig_direct_l(
          objective,
          [-1.0, 0.0],
          [1.0, 2.0],
          max_evaluations=budget,
          target_value?=target,
          relative_step_tolerance=step,
          sigma_relative_tolerance=sigma,
        )
      } else {
        @nlopt4m.nlopt_gn_orig_direct(
          objective,
          [-1.0, 0.0],
          [1.0, 2.0],
          max_evaluations=budget,
          target_value?=target,
          relative_step_tolerance=step,
          sigma_relative_tolerance=sigma,
        )
      }
      assert_true(
        if scenario <= 1 {
          result.termination is StopValue
        } else {
          result.termination is ParameterTolerance
        },
      )
      let expected = if scenario == 3 {
        if locally_biased {
          27
        } else {
          19
        }
      } else {
        11
      }
      assert_eq(result.evaluations, expected)
      if scenario != 3 {
        assert_true(result.x[0].abs() < 1.0e-12)
        assert_true((result.x[1] - 7.0 / 9.0).abs() < 1.0e-12)
      }
    }
  }
}
