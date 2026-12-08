///|
test "NLopt COBYLA fully fixed points and constraint tolerances" {
  let result = @search.nlopt_ln_cobyla(
    x => {
      value: x[0] * x[0],
      equalities: [x[0] - 0.4],
      inequalities: [x[0] - 0.6],
    },
    [0.5],
    [0.5],
    [0.5],
    [0.25],
    equality_count=1,
    inequality_count=1,
    equality_tolerances=[0.2],
    inequality_tolerances=[0.2],
  )
  assert_eq(result.termination, @search.NloptCobylaTermination::FixedDomain)
  assert_eq(result.evaluations, 1)
  assert_true(result.feasible)
  assert_true((result.violation - 0.1).abs() < 1.0e-15)
}

///|
test "NLopt COBYLA propagates callback and validation errors" {
  try
    @search.nlopt_ln_cobyla(
      _ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [-1.0],
      [1.0],
      [0.5],
      equality_count=0,
      inequality_count=0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
  try
    @search.nlopt_ln_cobyla(
      _ => { value: 0.0, equalities: [], inequalities: [], },
      [0.0],
      [-1.0],
      [1.0],
      [0.5],
      equality_count=1,
      inequality_count=0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected constraint count failure")
  }
  try
    @search.nlopt_ln_cobyla(
      _ => { value: 0.0, equalities: [], inequalities: [], },
      [0.0],
      [-1.0],
      [1.0],
      [0.0],
      equality_count=0,
      inequality_count=0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid initial step")
  }
}
