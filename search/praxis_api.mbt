///|
/// Derivative-free unconstrained principal-axis search. It combines
/// one-dimensional parabolic searches, displacement directions, a
/// curvature-weighted principal-axis update and quadratic extrapolation.
///
/// This is an independent PRAXIS-related method, not Brent's exact algorithm:
/// its line search, axis eigensolve, extrapolation and stopping differ. It
/// has no optimality certificate and does not guarantee global convergence.
/// `initial_step` and `step_tolerance` are absolute distances.
///
/// ```mbt check
/// test {
///   let result = @search.praxis(
///     x => (x[0] - 3.0) * (x[0] - 3.0),
///     [0.0],
///     target_value=1.0e-8,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn praxis(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  initial_step~ : Double = 1.0,
  step_tolerance~ : Double = 1.0e-8,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  praxis_search(
    objective,
    initial,
    UnboundedDomain,
    [
      for i in 0..<initial.length() => i
    ],
    initial_step,
    step_tolerance,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
/// Box-constrained variant of `praxis`. Line searches and quadratic
/// extrapolation are clipped to the finite box; fixed coordinates are
/// permitted. These bounds differ from NLopt PRAXIS's variable transform.
///
/// ```mbt check
/// test {
///   let result = @search.praxis_bounded(
///     x => (x[0] - 3.0) * (x[0] - 3.0),
///     [0.0],
///     [-1.0],
///     [1.0],
///     target_value=4.0,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn praxis_bounded(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step~ : Double = 1.0,
  step_tolerance~ : Double = 1.0e-8,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  praxis_search(
    objective,
    initial,
    BoxDomain(lo, hi, widths, axes),
    axes,
    initial_step,
    step_tolerance,
    max_iterations,
    max_evaluations,
    target_value,
  )
}
