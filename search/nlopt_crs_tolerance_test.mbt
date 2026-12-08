///|
test "NLopt CRS2-LM matches reference function and coordinate tolerances" {
  let expected_calls : Array[Int32] = [19, 19, 40, 40, 40, 26, 11, 19]
  for scenario in 0..<8 {
    let value_tolerance : @nlopt4m.Tolerance? = match scenario {
      0 => Some({ absolute: 0.1, relative: 0.0, })
      1 => Some({ absolute: 0.0, relative: 0.1, })
      6 => Some({ absolute: 1.0, relative: 0.0, })
      7 => Some({ absolute: 0.1, relative: 0.0, })
      _ => None
    }
    let step_tolerance : @nlopt4m.Tolerance? = match scenario {
      2 => Some({ absolute: 0.1, relative: 0.0, })
      3 => Some({ absolute: 0.0, relative: 0.1, })
      5 => Some({ absolute: 0.0, relative: 0.2, })
      6 => Some({ absolute: 0.5, relative: 0.0, })
      _ => None
    }
    let absolute_step_tolerances = if scenario == 4 {
      Some([0.2, 0.05])
    } else {
      None
    }
    let step_weights = if scenario == 5 { Some([0.1, 10.0]) } else { None }
    let result = @nlopt4m.nlopt_gn_crs2_lm(
      x => {
        let a = x[0] - 0.2
        let b = x[1] - 0.7
        a * a + 3.0 * b * b + 1.0
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed=42UL,
      population_size=7,
      max_evaluations=if scenario == 7 { 19 } else { 1000 },
      value_tolerance?,
      step_tolerance?,
      absolute_step_tolerances?,
      step_weights?,
    )
    if scenario == 7 {
      assert_true(result.termination is EvaluationLimit)
    } else if scenario < 2 || scenario == 6 {
      assert_true(result.termination is FunctionTolerance)
    } else {
      assert_true(result.termination is ParameterTolerance)
    }
    assert_eq(result.evaluations, expected_calls[scenario])
    let expected_x = if scenario == 6 {
      0.232460120021865
    } else if scenario < 2 || scenario == 7 {
      0.5556711142101457
    } else if scenario == 5 {
      0.37267928412671847
    } else {
      0.18253036019015487
    }
    let expected_y = if scenario == 6 {
      0.96902264491337775
    } else if scenario < 2 || scenario == 7 {
      0.63481691016572261
    } else if scenario == 5 {
      0.7112390054066714
    } else {
      0.63717990392007073
    }
    let expected_value = if scenario == 6 {
      1.2181732098204019
    } else if scenario < 2 || scenario == 7 {
      1.139248447084517
    } else if scenario == 5 {
      1.0301970808941094
    } else {
      1.0121442817295603
    }
    assert_true((result.x[0] - expected_x).abs() < 1.0e-12)
    assert_true((result.x[1] - expected_y).abs() < 1.0e-12)
    assert_true((result.value - expected_value).abs() < 1.0e-12)
  }
}

///|
test "NLopt CRS2-LM uses reference weights after eliminating fixed axes" {
  let result = @nlopt4m.nlopt_gn_crs2_lm(
    x => {
      let a = x[0] - 0.2
      let b = x[2] - 0.7
      a * a + 3.0 * b * b + 1.0
    },
    [0.8, 3.0, 1.8],
    [-1.0, 3.0, 0.0],
    [1.0, 3.0, 2.0],
    seed=42UL,
    population_size=7,
    step_tolerance={ absolute: 0.0, relative: 0.2, },
    step_weights=[0.1, 10.0, 0.2],
  )
  assert_true(result.termination is ParameterTolerance)
  assert_eq(result.evaluations, 26)
  assert_true((result.value - 1.0301970808941094).abs() < 1.0e-12)
}

///|
test "NLopt CRS2-LM rejects invalid tolerances before evaluation" {
  let calls = Ref(0)
  try
    @nlopt4m.nlopt_gn_crs2_lm(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      seed=42UL,
      absolute_step_tolerances=[0.1],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid coordinate tolerances")
  }
  try
    @nlopt4m.nlopt_gn_crs2_lm(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      seed=42UL,
      step_weights=[1.0, -1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid coordinate weights")
  }
  assert_eq(calls.val, 0)
}
