///|
test "NLopt BOBYQA public API matches pinned C stops and bounds" {
  let expected_x = [
    [1.0, 0.5],
    [1.0, 0.5],
    [0.25, -0.5],
    [0.30894033598145565, -0.41321703178921287],
    [0.25, -0.5],
    [0.5, -0.5],
    [0.25, -0.5, 0.4],
    [0.25],
    [0.25, -0.5],
    [0.25, -0.5],
    [0.25, -0.5, 0.1],
    [0.25, -0.5],
  ]
  let values = [
    3.5625, 3.5625, 0.0, 0.026067813920030342, 0.0, 0.0625, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0,
  ]
  let calls = [1, 2, 20, 7, 8, 20, 20, 11, 20, 16, 23, 20]
  let stops = [
    @search.NloptBobyqaTermination::EvaluationLimit,
    @search.NloptBobyqaTermination::EvaluationLimit,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::StopValue,
    @search.NloptBobyqaTermination::FunctionTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
    @search.NloptBobyqaTermination::ParameterTolerance,
  ]
  for case in 0..<12 {
    let initial = if case == 6 || case == 10 {
      [1.0, 0.5, 0.4]
    } else if case == 7 {
      [1.0]
    } else {
      [1.0, 0.5]
    }

    let lower = if case == 6 {
      [-1.0, -2.0, 0.4]
    } else if case == 10 {
      [-1.0, -2.0, -1.0]
    } else if case == 11 {
      [-(1.0 / 0.0), -2.0]
    } else if case == 7 {
      [-1.0]
    } else if case == 5 {
      [0.5, -2.0]
    } else {
      [-1.0, -2.0]
    }
    let upper = if case == 6 {
      [2.0, 1.0, 0.4]
    } else if case == 10 {
      [2.0, 1.0, 1.0]
    } else if case == 11 {
      [1.0 / 0.0, 1.0]
    } else if case == 7 {
      [2.0]
    } else {
      [2.0, 1.0]
    }
    let steps = if case == 6 || case == 10 {
      [0.5, 0.25, 0.2]
    } else if case == 7 {
      [0.5]
    } else if case == 8 {
      [0.5, -0.25]
    } else {
      [0.5, 0.25]
    }
    let xtol : @common.Tolerance? = if case == 2 || (case >= 5 && case != 9) {
      Some({ absolute: 1.0e-5, relative: 0.0, })
    } else {
      None
    }
    let ftol : @common.Tolerance? = if case == 4 {
      Some({ absolute: 0.1, relative: 0.0, })
    } else {
      None
    }
    let result = @search.nlopt_ln_bobyqa(
      x => {
        let value = (x[0] - 0.25) * (x[0] - 0.25)
        let value = if x.length() > 1 {
          value + 3.0 * (x[1] + 0.5) * (x[1] + 0.5)
        } else {
          value
        }
        if case == 10 {
          value + 2.0 * (x[2] - 0.1) * (x[2] - 0.1)
        } else {
          value
        }
      },
      initial,
      lower,
      upper,
      steps,
      max_evaluations=if case == 0 { 1 } else if case == 1 { 2 } else { 500 },
      target_value?=if case == 3 { Some(0.1) } else { None },
      step_tolerance?=xtol,
      absolute_step_tolerances?=if case == 9 {
        Some([1.0e-3, 1.0e-5])
      } else {
        None
      },
      value_tolerance?=ftol,
    )
    assert_eq(result.termination, stops[case])
    if result.evaluations != calls[case] {
      fail("case \{case}, expected \{calls[case]} evaluations: \{Repr(result)}")
    }
    for i in 0..<initial.length() {
      if (result.x[i] - expected_x[case][i]).abs() > 1.0e-9 {
        fail("case \{case}: \{Repr(result)}")
      }
    }
    assert_true((result.value - values[case]).abs() < 1.0e-10)
  }
}
