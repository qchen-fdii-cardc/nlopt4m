///|
test "original DIRECT facade matches pinned unconstrained references" {
  for locally_biased in [false, true] {
    let objective : (ArrayView[Double]) -> Double raise = x => {
      (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
    }
    let result = if locally_biased {
      @nlopt4m.nlopt_gn_orig_direct_l(
        objective,
        [-1.0, 0.0],
        [1.0, 2.0],
        max_evaluations=20,
      )
    } else {
      @nlopt4m.nlopt_gn_orig_direct(
        objective,
        [-1.0, 0.0],
        [1.0, 2.0],
        max_evaluations=20,
      )
    }
    assert_true(result.termination is EvaluationLimit)
    assert_eq(result.evaluations, if locally_biased { 23 } else { 29 })
    assert_true((result.x[0] - 0.22222222222222232).abs() < 1.0e-12)
    assert_true((result.x[1] - 0.70370370370370372).abs() < 1.0e-12)
    let fixed = if locally_biased {
      @nlopt4m.nlopt_gn_orig_direct_l(
        objective,
        [-1.0, 0.25],
        [1.0, 0.25],
        max_evaluations=20,
      )
    } else {
      @nlopt4m.nlopt_gn_orig_direct(
        objective,
        [-1.0, 0.25],
        [1.0, 0.25],
        max_evaluations=20,
      )
    }
    assert_eq(fixed.evaluations, 21)
    assert_true((fixed.x[0] - 0.19753086419753085).abs() < 1.0e-12)
    assert_eq(fixed.x[1], 0.25)
  }
}

///|
test "original DIRECT fixed domain and iteration limit" {
  let fixed = @nlopt4m.nlopt_gn_orig_direct(x => x[0] * x[0], [0.5], [0.5])
  assert_true(fixed.termination is FixedDomain)
  assert_eq(fixed.evaluations, 1)
  assert_eq(fixed.value, 0.25)
  let limited = @nlopt4m.nlopt_gn_orig_direct_l(
    x => x[0] * x[0],
    [-1.0],
    [1.0],
    max_iterations=0,
  )
  assert_true(limited.termination is IterationLimit)
  assert_eq(limited.evaluations, 3)
}

///|
test "original DIRECT rejects invalid objective values" {
  try @nlopt4m.nlopt_gn_orig_direct(_ => 0.0 / 0.0, [-1.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected invalid objective failure")
  }
}
