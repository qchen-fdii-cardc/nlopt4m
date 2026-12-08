///|
test "NLopt COBYLA public API matches pinned C traces and stopping" {
  let points = [
    [1.0, 0.5],
    [1.0, 0.5],
    [0.24999552082855891, -0.49999913125958906],
    [0.34999999999999998, -0.14999999999999983],
    [0.24997925557682554, -0.49996572316933635],
    [0.3500000127368102, -0.15000098312959342],
  ]
  let values = [
    3.5625, 3.5625, 2.2327106503444447e-11, 0.37750000000000045, 3.9550344538742939e-9,
    0.37749793797811565,
  ]
  let calls = [1, 2, 49, 6, 40, 27]
  let stops = [
    @search.NloptCobylaTermination::EvaluationLimit,
    @search.NloptCobylaTermination::EvaluationLimit,
    @search.NloptCobylaTermination::ParameterTolerance,
    @search.NloptCobylaTermination::StopValue,
    @search.NloptCobylaTermination::FunctionTolerance,
    @search.NloptCobylaTermination::ParameterTolerance,
  ]
  for case in 0..<6 {
    let constrained = case == 3 || case == 5
    let relative = if case == 5 { 1.0e-5 } else { 0.0 }
    let absolute = if case == 2 { 1.0e-5 } else { 0.0 }
    let ftol : @common.Tolerance? = if case == 4 {
      Some({ absolute: 1.0e-6, relative: 0.0, })
    } else {
      None
    }
    let xtol : @common.Tolerance? = if relative > 0.0 || absolute > 0.0 {
      Some({ absolute, relative, })
    } else {
      None
    }
    let target = if case == 3 { Some(0.5) } else { None }
    let budget = if case == 0 { 1 } else if case == 1 { 2 } else { 500 }
    let result = @search.nlopt_ln_cobyla(
      x => {
        let value = (x[0] - 0.25) * (x[0] - 0.25) +
          3.0 * (x[1] + 0.5) * (x[1] + 0.5)
        if constrained {
          {
            value,
            equalities: [x[0] - x[1] - 0.5],
            inequalities: [x[0] + x[1] - 0.2],
          }
        } else {
          { value, equalities: [], inequalities: [], }
        }
      },
      [1.0, 0.5],
      [-1.0, -2.0],
      [2.0, 1.0],
      [0.5, 0.25],
      equality_count=if constrained { 1 } else { 0 },
      inequality_count=if constrained { 1 } else { 0 },
      constraint_tolerance=1.0e-8,
      max_evaluations=budget,
      target_value?=target,
      step_tolerance?=xtol,
      value_tolerance?=ftol,
    )
    assert_eq(result.termination, stops[case])
    assert_eq(result.evaluations, calls[case])
    if (result.x[0] - points[case][0]).abs() > 1.0e-10 ||
      (result.x[1] - points[case][1]).abs() > 1.0e-10 ||
      (result.value - values[case]).abs() > 1.0e-10 {
      fail("case \{case}: \{Repr(result)}")
    }
  }
}
