///|
test "NLopt PRAXIS prioritizes its evaluation limit over the stop value" {
  let result = @search.nlopt_ln_praxis(
    x => (x[0] - 0.25) * (x[0] - 0.25) + 3.0 * (x[1] + 0.5) * (x[1] + 0.5),
    [1.0, 1.0],
    [-@double.infinity, -@double.infinity],
    [@double.infinity, @double.infinity],
    initial_step=1.0,
    seed=42UL,
    max_evaluations=1,
    target_value=100.0,
  )
  assert_eq(result.termination, EvaluationLimit)
  assert_eq(result.evaluations, 2)
  assert_eq(result.x, [1.0, 1.0])
}

///|
test "NLopt PRAXIS transforms bound endpoints and one-sided boxes" {
  for scenario in [0, 1] {
    let points : Array[Array[Double]] = []
    let result = @search.nlopt_ln_praxis(
      x => {
        points.push(x.to_owned())
        x[0] * x[0] + x[1] * x[1]
      },
      if scenario == 0 {
        [-2.0, 2.0]
      } else {
        [1.0, 1.0]
      },
      if scenario == 0 {
        [-2.0, -2.0]
      } else {
        [0.0, -@double.infinity]
      },
      if scenario == 0 {
        [2.0, 2.0]
      } else {
        [@double.infinity, 2.0]
      },
      initial_step=1.0,
      seed=42UL,
      max_evaluations=1,
    )
    let expected = if scenario == 0 {
      [-1.999999999998, 1.999999999998]
    } else {
      [1.0, 1.0]
    }
    assert_eq(result.termination, EvaluationLimit)
    assert_eq(points.length(), 2)
    for i in 0..<2 {
      assert_true((points[0][i] - expected[i]).abs() < 1.0e-15)
    }
  }
}

///|
test "NLopt PRAXIS reports invalid input, callback errors and overflow" {
  try
    @search.nlopt_ln_praxis(
      _ => 0.0,
      [0.0],
      [1.0],
      [2.0],
      initial_step=1.0,
      seed=1UL,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid bounds")
  }
  try
    @search.nlopt_ln_praxis(
      _ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [-1.0],
      [1.0],
      initial_step=1.0,
      seed=1UL,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
  try
    @search.nlopt_ln_praxis(
      _ => 0.0,
      [0.0],
      [-1.0e308],
      [1.0e308],
      initial_step=1.0,
      seed=1UL,
    )
  catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected bound-transform overflow")
  }
}
