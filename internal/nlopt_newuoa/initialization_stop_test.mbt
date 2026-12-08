///|
test "NEWUOA initialization honors evaluation and stop-value limits" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    (x[0] - 0.3) * (x[0] - 0.3) +
    2.0 * (x[1] + 0.4) * (x[1] + 0.4) +
    3.0 * (x[2] - 0.2) * (x[2] - 0.2) +
    0.4 * x[0] * x[1]
  }
  let limited = @nlopt_newuoa.initialize(
    [0.1, -0.2, 0.3],
    10,
    0.5,
    None,
    None,
    objective,
    max_evaluations=2,
  )
  assert_true(limited.stop is EvaluationLimit)
  assert_eq(limited.evaluations, 2)
  assert_eq(limited.best_point, [0.1, -0.2, 0.3])
  assert_true((limited.best_value - 0.142).abs() < 1.0e-12)
  let target = @nlopt_newuoa.initialize(
    [0.1, -0.2, 0.3],
    10,
    0.5,
    None,
    None,
    objective,
    max_evaluations=10,
    stop_value=0.14,
  )
  assert_true(target.stop is StopValue)
  assert_eq(target.evaluations, 8)
  assert_eq(target.best_point, [0.6, -0.7, 0.3])
  assert_true((target.best_value - 0.132).abs() < 1.0e-12)
  let equal = @nlopt_newuoa.initialize(
    [0.1, -0.2, 0.3],
    5,
    0.5,
    None,
    None,
    _ => 1.0,
    max_evaluations=5,
    stop_value=1.0,
  )
  assert_true(equal.stop is Initialized)
  assert_eq(equal.evaluations, 5)
  let bounded = @nlopt_newuoa.initialize(
    [0.1, -0.2, 0.3],
    10,
    0.5,
    Some([-0.1, -0.4, 0.1]),
    Some([0.3, 0.0, 0.5]),
    objective,
    stop_value=0.1,
  )
  assert_true(bounded.stop is StopValue)
  assert_eq(bounded.evaluations, 2)
  assert_eq(bounded.best_point, [0.3, -0.2, 0.3])
  let last_allowed = @nlopt_newuoa.initialize(
    [0.1, -0.2, 0.3],
    10,
    0.5,
    Some([-0.1, -0.4, 0.1]),
    Some([0.3, 0.0, 0.5]),
    objective,
    max_evaluations=2,
    stop_value=0.1,
  )
  assert_true(last_allowed.stop is StopValue)
  assert_eq(last_allowed.evaluations, 2)
}

///|
test "NEWUOA initialization rejects nonpositive evaluation budget" {
  try
    @nlopt_newuoa.initialize(
      [0.0, 0.0],
      5,
      1.0,
      None,
      None,
      _ => 0.0,
      max_evaluations=0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid evaluation budget")
  }
}
