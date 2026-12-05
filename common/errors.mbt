///|
/// Errors detected by the optimizer; errors raised by callbacks propagate.
#derive(Debug)
pub(all) suberror OptimizeError {
  InvalidInput(String)
  InvalidEvaluation(String)
  NumericalFailure(String)
  LineSearchFailed
}
