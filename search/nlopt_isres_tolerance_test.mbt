///|
test "NLopt ISRES matches reference function and coordinate tolerances" {
  let expected_calls : Array[Int32] = [11, 3, 34, 34, 34, 34, 11, 34]
  for scenario in 0..<8 {
    let value_tolerance : @nlopt4m.Tolerance? = match scenario {
      0 => Some({ absolute: 0.1, relative: 0.0, })
      1 => Some({ absolute: 0.0, relative: 0.5, })
      6 => Some({ absolute: 0.1, relative: 0.0, })
      _ => None
    }
    let step_tolerance : @nlopt4m.Tolerance? = match scenario {
      2 => Some({ absolute: 0.1, relative: 0.0, })
      3 => Some({ absolute: 0.0, relative: 0.5, })
      5 => Some({ absolute: 0.0, relative: 0.2, })
      7 => Some({ absolute: 0.1, relative: 0.0, })
      _ => None
    }
    let absolute_step_tolerances = if scenario == 4 {
      Some([0.2, 0.05])
    } else {
      None
    }
    let step_weights = if scenario == 5 { Some([0.1, 10.0]) } else { None }
    let result = @nlopt4m.nlopt_gn_isres(
      x => {
        let a = x[0] - 0.2
        let b = x[1] - 0.7
        {
          value: a * a + 3.0 * b * b + 1.0,
          equalities: [x[0] - x[1] - 0.1],
          inequalities: [0.8 - x[0] - x[1]],
        }
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed=42UL,
      population_size=14,
      constraint_tolerance=0.05,
      max_evaluations=if scenario == 6 {
        11
      } else if scenario == 7 {
        34
      } else {
        1000
      },
      value_tolerance?,
      step_tolerance?,
      absolute_step_tolerances?,
      step_weights?,
    )
    if scenario < 2 || scenario == 6 {
      assert_true(result.termination is FunctionTolerance)
    } else {
      assert_true(result.termination is ParameterTolerance)
    }
    assert_eq(result.evaluations, expected_calls[scenario])
    let expected_x = if scenario == 0 || scenario == 6 {
      0.22370578944475894
    } else if scenario == 1 {
      -0.68796271911512696
    } else {
      0.30839405450775248
    }
    let expected_y = if scenario == 0 || scenario == 6 {
      0.27898772130408367
    } else if scenario == 1 {
      0.31198904067240529
    } else {
      0.2840769419674784
    }
    let expected_value = if scenario == 0 || scenario == 6 {
      1.5323159808913829
    } else if scenario == 1 {
      2.2401353042132905
    } else {
      1.5307252416620025
    }
    assert_true((result.x[0] - expected_x).abs() < 1.0e-12)
    assert_true((result.x[1] - expected_y).abs() < 1.0e-12)
    assert_true((result.value - expected_value).abs() < 1.0e-12)
  }
}

///|
test "NLopt ISRES applies individual constraint tolerances" {
  for feasible in [true, false] {
    let result = @nlopt4m.nlopt_gn_isres(
      _ => { value: 0.0, equalities: [0.1], inequalities: [-0.2, -0.2], },
      [0.8],
      [-1.0],
      [1.0],
      seed=42UL,
      max_evaluations=1,
      target_value=1.0,
      equality_tolerances=[0.2],
      inequality_tolerances=[0.25, if feasible { 0.25 } else { 0.1 }],
    )
    assert_eq(result.feasible, feasible)
    if feasible {
      assert_true(result.termination is StopValue)
    } else {
      assert_true(result.termination is EvaluationLimit)
    }
    assert_eq(result.evaluations, 1)
  }
}

///|
test "NLopt ISRES rejects invalid per-constraint tolerances" {
  let calls = Ref(0)
  try
    @nlopt4m.nlopt_gn_isres(
      _ => {
        calls.val += 1
        { value: 0.0, equalities: [], inequalities: [], }
      },
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
      equality_tolerances=[-1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid constraint tolerance")
  }
  assert_eq(calls.val, 0)
  try
    @nlopt4m.nlopt_gn_isres(
      _ => {
        calls.val += 1
        { value: 0.0, equalities: [], inequalities: [], }
      },
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
      equality_tolerances=[0.1],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected mismatched constraint tolerance count")
  }
  assert_eq(calls.val, 1)
}

///|
test "NLopt ISRES uses reference weights after eliminating fixed axes" {
  let result = @nlopt4m.nlopt_gn_isres(
    x => {
      let a = x[0] - 0.2
      let b = x[2] - 0.7
      {
        value: a * a + 3.0 * b * b + 1.0,
        equalities: [x[0] - x[2] - 0.1],
        inequalities: [0.8 - x[0] - x[2]],
      }
    },
    [0.8, 3.0, 1.8],
    [-1.0, 3.0, 0.0],
    [1.0, 3.0, 2.0],
    seed=42UL,
    population_size=14,
    constraint_tolerance=0.05,
    step_tolerance={ absolute: 0.0, relative: 0.2, },
    step_weights=[0.1, 10.0, 0.2],
  )
  assert_true(result.termination is ParameterTolerance)
  assert_eq(result.evaluations, 34)
  assert_true((result.value - 1.5307252416620025).abs() < 1.0e-12)
}
