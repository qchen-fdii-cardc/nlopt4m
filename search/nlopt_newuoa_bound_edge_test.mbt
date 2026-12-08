///|
test "NEWUOA_BOUND preserves pinned C unclipped initialization result" {
  let result = @search.nlopt_ln_newuoa_bound(
    x => -x[0] - x[1],
    [0.0, 0.0],
    [0.0, 0.0],
    [0.1, 0.1],
    [0.5, 0.5],
    max_evaluations=5,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.x, [0.5, 0.0])
  assert_true((result.value + 0.1).abs() < 1.0e-12)
}
