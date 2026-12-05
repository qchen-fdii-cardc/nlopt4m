///|
pub fn evaluate(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  x : ArrayView[Double],
) -> (Double, Array[Double], Double) raise {
  let (value, gradient) = objective(x)
  if !value.is_finite() {
    raise OptimizeError::InvalidEvaluation("objective value must be finite")
  }
  if gradient.length() != x.length() {
    raise OptimizeError::InvalidEvaluation("gradient dimension must match x")
  }
  for g in gradient {
    if !g.is_finite() {
      raise OptimizeError::InvalidEvaluation("gradient must be finite")
    }
  }
  let norm = gradient_norm(gradient[:])
  if !norm.is_finite() {
    raise OptimizeError::NumericalFailure("gradient norm overflow")
  }
  (value, gradient.copy(), norm)
}
