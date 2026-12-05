///|
/// A trial accepted by Armijo sufficient-decrease backtracking.
#derive(Debug)
pub(all) struct ArmijoStep {
  alpha : Double
  value : Double
  evaluations : Int32
}

///|
/// Backtrack along a descent direction using a value-only trial callback.
/// The caller supplies the origin value and gradient; they are not included
/// in the returned evaluation count. Callback errors propagate.
///
/// ```mbt check
/// test {
///   let step = @line_search.armijo(4.0, [-4.0], [1.0], a => (a - 2.0) * (a - 2.0))
///   assert_true(step.value < 4.0)
/// }
/// ```
pub fn armijo(
  value : Double,
  gradient : ArrayView[Double],
  direction : ArrayView[Double],
  objective : (Double) -> Double raise,
  initial_step~ : Double = 1.0,
  contraction~ : Double = 0.5,
  sufficient_decrease~ : Double = 0.2,
  max_evaluations~ : Int32 = 60,
) -> ArmijoStep raise {
  if !value.is_finite() ||
    gradient.is_empty() ||
    gradient.length() != direction.length() ||
    gradient.any(v => !v.is_finite()) ||
    direction.any(v => !v.is_finite()) ||
    !initial_step.is_finite() ||
    initial_step <= 0.0 ||
    !contraction.is_finite() ||
    contraction <= 0.0 ||
    contraction >= 1.0 ||
    !sufficient_decrease.is_finite() ||
    sufficient_decrease <= 0.0 ||
    sufficient_decrease >= 1.0 ||
    max_evaluations < 1 {
    raise OptimizeError::InvalidInput("invalid Armijo arguments")
  }
  let slope = dot(gradient, direction)
  if !slope.is_finite() || slope >= 0.0 {
    raise OptimizeError::InvalidInput(
      "Armijo direction must be finite and descending",
    )
  }
  let mut alpha = initial_step
  for evaluations in 1..<=max_evaluations {
    let trial = objective(alpha)
    if !trial.is_finite() {
      raise OptimizeError::InvalidEvaluation("invalid Armijo trial")
    }
    let bound = value + sufficient_decrease * alpha * slope
    if !bound.is_finite() {
      raise OptimizeError::NumericalFailure("Armijo bound overflow")
    }
    if trial <= bound {
      return { alpha, value: trial, evaluations, }
    }
    alpha *= contraction
    if alpha == 0.0 {
      raise OptimizeError::LineSearchFailed
    }
  }
  raise OptimizeError::LineSearchFailed
}
