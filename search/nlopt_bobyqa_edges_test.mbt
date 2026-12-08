///|
test "NLopt BOBYQA handles fixed domains and invalid problems" {
  let mut calls = 0
  let fixed = @search.nlopt_ln_bobyqa(
    x => {
      calls += 1
      x[0] * x[0] + x[1] * x[1]
    },
    [1.0, -2.0],
    [1.0, -2.0],
    [1.0, -2.0],
    [0.5, 0.5],
  )
  assert_eq(fixed.termination, FixedDomain)
  assert_eq(fixed.evaluations, 1)
  assert_eq(fixed.value, 5.0)
  assert_eq(calls, 1)
  let equal_target = @search.nlopt_ln_bobyqa(
    _ => 1.0,
    [0.0],
    [-2.0],
    [2.0],
    [0.5],
    target_value=1.0,
    max_evaluations=1,
  )
  assert_eq(equal_target.termination, EvaluationLimit)
  try
    @search.nlopt_ln_bobyqa(x => x[0] * x[0], [0.4], [0.0], [0.8], [0.5])
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected narrow bound error")
  }
  try
    @search.nlopt_ln_bobyqa(_ => 0.0 / 0.0, [0.0], [-1.0], [1.0], [0.5])
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected nonfinite objective error")
  }
}
