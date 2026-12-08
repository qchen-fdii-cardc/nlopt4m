///|
test "NLopt DIRECT variants match pinned function and coordinate tolerances" {
  let expected_calls : Array[Array[Int32]] = [
    [7, 7, 7, 7, 19],
    [7, 7, 7, 7, 15],
    [5, 5, 5, 5, 17],
    [7, 7, 7, 7, 15],
  ]
  for variant in 0..<4 {
    for case in 0..<5 {
      let absolute : @nlopt4m.Tolerance = { absolute: 0.1, relative: 0.0, }
      let relative : @nlopt4m.Tolerance = { absolute: 0.0, relative: 0.1, }
      let wide_absolute : @nlopt4m.Tolerance = { absolute: 0.5, relative: 0.0, }
      let wide_relative : @nlopt4m.Tolerance = { absolute: 0.0, relative: 0.5, }
      let value_tolerance = match case {
        0 => Some(absolute)
        1 => Some(relative)
        _ => None
      }

      let step_tolerance = match case {
        2 => Some(wide_absolute)
        3 => Some(wide_relative)
        _ => None
      }
      let absolute_step_tolerances = if case == 4 {
        Some([0.6, 0.2])
      } else {
        None
      }
      let objective : (ArrayView[Double]) -> Double raise = x => {
        let a = x[0] - 0.2
        let b = x[1] - 0.7
        a * a + 3.0 * b * b + 1.0
      }
      let result = match variant {
        0 =>
          @nlopt4m.nlopt_gn_direct(
            objective,
            [0.0, 0.0],
            [1.0, 1.0],
            step_tolerance?,
            value_tolerance?,
            absolute_step_tolerances?,
          )
        1 =>
          @nlopt4m.nlopt_gn_direct_l(
            objective,
            [0.0, 0.0],
            [1.0, 1.0],
            step_tolerance?,
            value_tolerance?,
            absolute_step_tolerances?,
          )
        2 =>
          @nlopt4m.nlopt_gn_direct_l_rand(
            objective,
            [0.0, 0.0],
            [1.0, 1.0],
            seed=42UL,
            step_tolerance?,
            value_tolerance?,
            absolute_step_tolerances?,
          )
        _ =>
          @nlopt4m.nlopt_gn_direct_noscal(
            objective,
            [0.0, 0.0],
            [1.0, 1.0],
            step_tolerance?,
            value_tolerance?,
            absolute_step_tolerances?,
          )
      }
      if case < 2 {
        assert_true(result.termination is FunctionTolerance)
      } else {
        assert_true(result.termination is ParameterTolerance)
      }
      assert_eq(result.evaluations, expected_calls[variant][case])
      let expected_x = if case == 4 && variant == 2 {
        0.20370370370370372
      } else {
        0.16666666666666669
      }
      let expected_y = if case == 4 {
        0.7222222222222221
      } else {
        0.83333333333333326
      }
      let expected_value = if case != 4 {
        1.0544444444444445
      } else if variant == 2 {
        1.0014951989026064
      } else {
        1.0025925925925925
      }
      assert_true((result.x[0] - expected_x).abs() < 1.0e-12)
      assert_true((result.x[1] - expected_y).abs() < 1.0e-12)
      assert_true((result.value - expected_value).abs() < 1.0e-12)
    }
  }
}

///|
test "NLopt DIRECT converts coordinate tolerances for scaled and fixed axes" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    let a = x[0] - 1.2
    let b = x[2] - 0.7
    a * a + 3.0 * b * b + 1.0
  }
  for scaled in [true, false] {
    let result = if scaled {
      @nlopt4m.nlopt_gn_direct(objective, [-9.0, 3.0, -1.0], [9.0, 3.0, 1.0], absolute_step_tolerances=[
        4.5, 100.0, 0.4,
      ])
    } else {
      @nlopt4m.nlopt_gn_direct_noscal(
        objective,
        [-9.0, 3.0, -1.0],
        [9.0, 3.0, 1.0],
        absolute_step_tolerances=[4.5, 100.0, 0.4],
      )
    }
    assert_true(result.termination is ParameterTolerance)
    assert_eq(result.evaluations, if scaled { 19 } else { 589 })
    let expected_x = if scaled { 2.0 } else { 1.199999832739874 }
    let expected_y = if scaled {
      0.66666666666666652
    } else {
      0.69999993727745247
    }
    assert_true((result.x[0] - expected_x).abs() < 1.0e-12)
    assert_eq(result.x[1], 3.0)
    assert_true((result.x[2] - expected_y).abs() < 1.0e-12)
  }
}

///|
test "NLopt DIRECT reports an exact target after a subdivision round" {
  let result = @nlopt4m.nlopt_gn_direct(
    x => if x[0] < 0.1 { 0.0 } else { 1.0 },
    [0.0],
    [1.0],
    target_value=0.0,
    max_evaluations=100,
  )
  assert_true(result.termination is FunctionTolerance)
  assert_eq(result.evaluations, 9)
  assert_eq(result.value, 0.0)
}

///|
test "NLopt DIRECT validates coordinate tolerance shape and values before evaluation" {
  let calls = Ref(0)
  for tolerances in [[0.1], [0.1, -0.1]] {
    try
      @nlopt4m.nlopt_gn_direct(
        _ => {
          calls.val += 1
          0.0
        },
        [0.0, 0.0],
        [1.0, 1.0],
        absolute_step_tolerances=tolerances,
      )
    catch {
      @nlopt4m.OptimizeError::InvalidInput(_) => ()
      error => fail("unexpected error: \{error}")
    } noraise {
      _ => fail("expected invalid coordinate tolerance")
    }
  }
  try
    @nlopt4m.nlopt_gn_direct(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0, 0.0],
      [1.0, 1.0],
      step_tolerance={ absolute: 0.1, relative: 0.0, },
      absolute_step_tolerances=[0.1, 0.1],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected conflicting coordinate tolerances")
  }
  assert_eq(calls.val, 0)
}

///|
test "NLopt DIRECT prioritizes parameter tolerance and ignores a flat function" {
  let tolerance : @nlopt4m.Tolerance = { absolute: 0.5, relative: 0.0, }
  let both = @nlopt4m.nlopt_gn_direct(
    x => {
      let a = x[0] - 0.2
      let b = x[1] - 0.7
      a * a + 3.0 * b * b + 1.0
    },
    [0.0, 0.0],
    [1.0, 1.0],
    step_tolerance=tolerance,
    value_tolerance=tolerance,
  )
  assert_true(both.termination is ParameterTolerance)
  let flat = @nlopt4m.nlopt_gn_direct(
    _ => 1.0,
    [0.0],
    [1.0],
    value_tolerance=tolerance,
    max_evaluations=20,
  )
  assert_true(flat.termination is EvaluationLimit)
  assert_eq(flat.evaluations, 20)
}
