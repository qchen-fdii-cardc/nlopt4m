///|
/// Central directional difference using two value-only context evaluations.
/// The direction is not normalized and trials are not projected onto bounds.
/// A stop or error on the second probe leaves the first evaluation charged.
///
/// ```mbt check
/// test {
///   let context = @nlopt4m.EvaluationContext::new(x => x[0] * x[0], 1)
///   let derivative = @nlopt4m.directional_difference(context, [2.0], [1.0], 0.001)
///   assert_true((derivative - 4.0).abs() < 1.0e-9)
///   assert_eq(context.evaluations(), 2)
/// }
/// ```
pub fn directional_difference(
  context : EvaluationContext,
  x : ArrayView[Double],
  direction : ArrayView[Double],
  step : Double,
) -> Double raise {
  if x.length() != context.dimension ||
    x.any(v => !v.is_finite()) ||
    direction.length() != x.length() ||
    direction.any(v => !v.is_finite()) ||
    !step.is_finite() ||
    step <= 0.0 {
    raise OptimizeError::InvalidInput("invalid directional difference inputs")
  }
  let denominator = 2.0 * step
  if !denominator.is_finite() {
    raise OptimizeError::NumericalFailure("difference denominator overflow")
  }
  let plus = x.mapi((i, value) => value + step * direction[i])
  let minus = x.mapi((i, value) => value - step * direction[i])
  let difference = (context.evaluate(plus[:]) - context.evaluate(minus[:])) /
    denominator
  if !difference.is_finite() {
    raise OptimizeError::NumericalFailure("directional difference overflow")
  }
  difference
}
