///|
test "directional difference uses the supplied direction and budget" {
  let context = @nlopt4m.EvaluationContext::new(
    x => x[0] * x[0] + 3.0 * x[1],
    2,
  )
  let derivative = @nlopt4m.directional_difference(
    context,
    [2.0, 1.0],
    [2.0, -1.0],
    0.001,
  )
  assert_true((derivative - 5.0).abs() < 1.0e-9)
  assert_eq(context.evaluations(), 2)
  assert_eq(context.gradient_evaluations(), 0)
}

///|
test "directional difference retains first probe when budget stops second" {
  let context = @nlopt4m.EvaluationContext::new(
    x => x[0] * x[0],
    1,
    max_evaluations=1,
  )
  try @nlopt4m.directional_difference(context, [1.0], [1.0], 0.5) catch {
    @nlopt4m.EvaluationContextError::SearchStopped(MaxEvaluations) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected budget stop")
  }
  assert_eq(context.evaluations(), 1)
  assert_eq(context.best().unwrap().x, [1.5])
  try @nlopt4m.directional_difference(context, [1.0], [], 0.5) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid direction")
  }
  assert_eq(context.evaluations(), 1)
}
