///|
test "NLopt NEWUOA public methods match selected pinned C results" {
  for case in 0..<5 {
    let bounded = case == 1 || case == 2 || case == 4
    let fixed = case == 2
    let limit = if case < 3 { 15 } else { 100 }
    let initial = if fixed { [0.1, -0.2, 0.4] } else { [0.1, -0.2] }
    let steps = if fixed { [0.5, 0.7, 0.2] } else { [0.5, 0.7] }
    let objective : (ArrayView[Double]) -> Double raise = x => {
      (x[0] - 0.3) * (x[0] - 0.3) +
      2.0 * (x[1] + 0.4) * (x[1] + 0.4) +
      0.3 * x[0] * x[1]
    }
    let result = if bounded {
      @search.nlopt_ln_newuoa_bound(
        objective,
        initial,
        if fixed {
          [-0.3, -0.6, 0.4]
        } else {
          [-0.3, -0.6]
        },
        if fixed {
          [0.6, 0.4, 0.4]
        } else {
          [0.6, 0.4]
        },
        steps,
        max_evaluations=limit,
        step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
      )
    } else {
      @search.nlopt_ln_newuoa(
        objective,
        initial,
        steps,
        max_evaluations=limit,
        step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
      )
    }
    if limit == 15 {
      assert_true(result.termination is EvaluationLimit)
      assert_eq(result.evaluations, 15)
    } else {
      assert_true(result.termination is Success)
    }
    let expected = if limit == 100 {
      [0.36409607395275734, -0.42730720560217927]
    } else if bounded {
      [0.36607681358365451, -0.42779257682526167]
    } else {
      [0.36406379088734991, -0.42734863882490487]
    }
    let tolerance = if bounded && limit == 15 { 1.0e-3 } else { 5.0e-5 }
    for i in 0..<2 {
      assert_true((result.x[i] - expected[i]).abs() < tolerance)
    }
    if fixed {
      assert_eq(result.x[2], 0.4)
    }
    assert_true((result.value - -0.041074589127686426).abs() < 1.0e-4)
  }
}

///|
test "NEWUOA fixed domain and unsupported free dimension" {
  let fixed = @search.nlopt_ln_newuoa_bound(
    x => x[0] + x[1],
    [1.0, 2.0],
    [1.0, 2.0],
    [1.0, 2.0],
    [0.5, 0.5],
  )
  assert_true(fixed.termination is FixedDomain)
  assert_eq(fixed.evaluations, 1)
  assert_eq(fixed.value, 3.0)
  try @search.nlopt_ln_newuoa(x => x[0] * x[0], [1.0], [0.5]) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid free dimension")
  }
}
