///|
/// Derivative-free unconstrained search using a fully interpolated quadratic
/// model and a spherical trust region. Step sizes are absolute. No artificial
/// bounds are imposed on the search points.
///
/// The model is rebuilt from a full quadratic interpolation set each
/// iteration. Unlike NLopt NEWUOA, this method does not maintain NEWUOA's
/// smaller interpolation set, minimum-change Hessian or geometry updates.
/// Stagnation is not an optimality certificate; evaluations of partial models
/// count towards the budget, and callback errors propagate.
///
/// ```mbt check
/// test {
///   let result = @search.unbounded_quadratic_search(
///     x => (x[0] - 3.0) * (x[0] - 3.0),
///     [0.0],
///     initial_step=2.0,
///     target_value=1.0e-8,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn unbounded_quadratic_search(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  initial_step~ : Double = 1.0,
  step_tolerance~ : Double = 1.0e-8,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> SearchSolution raise {
  if initial.is_empty() || initial.any(x => !x.is_finite()) {
    raise OptimizeError::InvalidInput(
      "initial point must be nonempty and finite",
    )
  }
  if initial.length() > 46339 {
    raise OptimizeError::InvalidInput(
      "quadratic interpolation dimension overflow",
    )
  }
  if !initial_step.is_finite() ||
    initial_step <= 0.0 ||
    !step_tolerance.is_finite() ||
    step_tolerance <= 0.0 {
    raise OptimizeError::InvalidInput("invalid absolute step or tolerance")
  }
  validate_search_limits(max_iterations, max_evaluations, target_value)
  quadratic_search_impl(
    objective,
    initial,
    UnboundedDomain,
    initial_step,
    step_tolerance,
    max_iterations,
    max_evaluations,
    target_value,
    observer,
  )
}
