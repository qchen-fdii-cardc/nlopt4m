///|
/// Mixed absolute and relative stagnation tolerance. At least one component
/// must be positive; a stagnation stop is not a convergence certificate.
#derive(Debug, Eq)
pub(all) struct Tolerance {
  absolute : Double
  relative : Double
}

///|
fn validate_tolerance(tolerance : Tolerance?) -> Unit raise OptimizeError {
  if tolerance is Some(t) &&
    (
      !t.absolute.is_finite() ||
      !t.relative.is_finite() ||
      t.absolute < 0.0 ||
      t.relative < 0.0 ||
      (t.absolute == 0.0 && t.relative == 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid stagnation tolerance")
  }
}

///|
fn stagnation_reason(
  previous_x : ArrayView[Double],
  previous_value : Double,
  next_x : ArrayView[Double],
  next_value : Double,
  step_tolerance : Tolerance?,
  value_tolerance : Tolerance?,
) -> Termination? raise OptimizeError {
  if step_tolerance is Some(tolerance) {
    let delta = next_x.mapi((i, value) => value - previous_x[i])
    let difference = gradient_norm(delta[:])
    let scale = gradient_norm(previous_x).max(gradient_norm(next_x))
    if !difference.is_finite() || !scale.is_finite() {
      raise OptimizeError::NumericalFailure("step tolerance norm overflow")
    }
    if difference <= tolerance.absolute + tolerance.relative * scale {
      return Some(StepStagnation)
    }
  }
  if value_tolerance is Some(tolerance) {
    let difference = (next_value - previous_value).abs()
    let scale = next_value.abs().max(previous_value.abs())
    if !difference.is_finite() {
      raise OptimizeError::NumericalFailure("objective tolerance overflow")
    }
    if difference <= tolerance.absolute + tolerance.relative * scale {
      return Some(ObjectiveStagnation)
    }
  }
  None
}
