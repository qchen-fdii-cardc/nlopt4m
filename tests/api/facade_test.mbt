///|
test "root and local package share solver types" {
  let algorithm = @nlopt4m.Algorithm::Lbfgs(3)
  let objective : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    (0.5 * x[0] * x[0], [x[0]])
  }
  let via_root = @nlopt4m.minimize(objective, [2.0], algorithm~)
  let via_package = @local.minimize(objective, [2.0], algorithm~)
  assert_eq(via_root.x, via_package.x)
  assert_true(via_root.termination is @nlopt4m.Termination::GradientTolerance)
}

///|
test "re-exported evaluation context retains its methods" {
  let context : @nlopt4m.EvaluationContext = @search.EvaluationContext::new(
    x => x[0] * x[0],
    1,
  )
  assert_eq(context.evaluate([2.0]), 4.0)
  assert_eq(context.evaluations(), 1)
  assert_eq(context.best().unwrap().value, 4.0)
}
