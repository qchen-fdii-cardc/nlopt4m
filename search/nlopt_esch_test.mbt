///|
test "NLopt ESCH matches seeded multi-generation reference trials" {
  let traces : Array[Array[Array[Double]]] = [
    [
      [0.8, 1.8],
      [0.06405332162065025, 0.3748287485850379],
      [-0.62510285556076217, 1.4473507881344965],
      [0.065759369993525274, 1.1532052575030405],
      [0.06405332162065025, 0.3748287485850379],
      [0.06405332162065025, 1.4473507881344965],
      [-0.62510285556076217, 1.1532052575030405],
      [0.2911272154545399, 1.4473507881344965],
      [-0.62510285556076217, 1.4473507881344965],
      [0.8, 1.4473507881344965],
      [0.06405332162065025, 0.3748287485850379],
      [0.06405332162065025, 0.13435392349940681],
      [0.065759369993525274, 0.28271158573117183],
      [0.06405332162065025, 0.52494567058267161],
      [0.06405332162065025, 0.3748287485850379],
    ],
    [
      [0.8, 1.8],
      [-0.79611464805919496, 0.43157880571851653],
      [-0.88294384279662919, 0.74955309756392918],
      [0.11996258537147009, 1.2876217669404144],
      [-0.79611464805919496, 0.43157880571851653],
      [0.8, 1.1357899105652969],
      [0.8, 0.74955309756392918],
      [0.8, 1.2876217669404144],
      [-0.79611464805919496, 1.8],
      [0.11996258537147009, 0.43157880571851653],
      [0.8, 0.74955309756392918],
      [0.8, 1.1357899105652969],
      [0.064597860083106529, 0.43157880571851653],
      [0.11996258537147009, 0.43157880571851653],
      [0.11996258537147009, 0.43157880571851653],
    ],
  ]
  let seeds : Array[UInt64] = [42UL, 19UL]
  for index in 0..<2 {
    let calls = Ref(0)
    let result = @nlopt4m.nlopt_gn_esch(
      x => {
        let i = calls.val
        calls.val += 1
        let slot = if i < 12 {
          Some(i)
        } else {
          match i {
            19 => Some(12)
            28 => Some(13)
            33 => Some(14)
            _ => None
          }
        }
        if slot is Some(j) {
          for k in 0..<2 {
            assert_true((x[k] - traces[index][j][k]).abs() < 1.0e-12)
          }
        }
        let a = x[0] - 0.2
        let b = x[1] - 0.7
        a * a + 3.0 * b * b
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed=seeds[index],
      population_size=4,
      max_evaluations=34,
    )
    assert_true(result.termination is EvaluationLimit)
    assert_eq(calls.val, 34)
    assert_eq(result.evaluations, 34)
    let expected = if index == 0 {
      0.11041355410562989
    } else {
      0.22255580035891284
    }
    assert_true((result.value - expected).abs() < 1.0e-12)
  }
}

///|
test "NLopt ESCH handles fixed coordinates and initial stop precedence" {
  let fixed = @nlopt4m.nlopt_gn_esch(
    x => {
      assert_eq(x[1], 3.0)
      let a = x[0] - 0.2
      let b = x[2] - 0.7
      a * a + 3.0 * b * b
    },
    [0.8, 3.0, 1.8],
    [-1.0, 3.0, 0.0],
    [1.0, 3.0, 2.0],
    seed=42UL,
    population_size=4,
    max_evaluations=34,
  )
  assert_true(fixed.termination is EvaluationLimit)
  assert_eq(fixed.evaluations, 34)
  assert_true((fixed.value - 0.11041355410562989).abs() < 1.0e-12)
  for target in [2.0, 1.0] {
    let result = @nlopt4m.nlopt_gn_esch(
      _ => 1.0,
      [0.8],
      [-1.0],
      [1.0],
      seed=42UL,
      max_evaluations=1,
      target_value=target,
    )
    if target == 2.0 {
      assert_true(result.termination is StopValue)
    } else {
      assert_true(result.termination is EvaluationLimit)
    }
    assert_eq(result.evaluations, 1)
  }
}

///|
test "NLopt ESCH seeds independently and validates population" {
  let traces : Array[Array[Array[Double]]] = []
  for seed in [42UL, 4294967338UL, 42UL] {
    let points : Array[Array[Double]] = []
    ignore(
      @nlopt4m.nlopt_gn_esch(
        x => {
          points.push(x.to_owned())
          x[0] * x[0]
        },
        [0.8],
        [-1.0],
        [1.0],
        seed~,
        population_size=4,
        max_evaluations=20,
      ),
    )
    traces.push(points)
  }
  assert_eq(traces[0], traces[1])
  assert_eq(traces[0], traces[2])
  let calls = Ref(0)
  try
    @nlopt4m.nlopt_gn_esch(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
      population_size=-1,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid population")
  }
  assert_eq(calls.val, 0)
  let fixed = @nlopt4m.nlopt_gn_esch(x => x[0], [2.0], [2.0], [2.0], seed=42UL)
  assert_true(fixed.termination is FixedDomain)
  assert_eq(fixed.evaluations, 1)
  try
    @nlopt4m.nlopt_gn_esch(
      _ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}
