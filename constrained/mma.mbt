///|
/// Result of a bounded moving-asymptote search.
/// `constraint_violation` is the maximum raw inequality violation.
#derive(Debug)
pub(all) struct MmaSolution {
  x : Array[Double]
  value : Double
  constraint_violation : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : Termination
}

///|
/// Moving-asymptote optimization for a finite box and nonlinear inequalities
/// `g(x)>=0`. Every callback supplies the objective and constraint gradients;
/// equality constraints are rejected.
///
/// The convex separable rational models use poles outside a bounded
/// normalized step and adapt their distances after accepted steps. A bounded
/// dual with an L1 infeasibility penalty solves each model, and nonconservative
/// trials increase model curvature. This independent variant uses its own
/// asymptote updates, dual and stopping rules; it is not NLopt-equivalent.
///
/// The best feasible evaluated point is returned, or the least-violating one
/// if none is feasible. Evaluations include rejected trials. Step stagnation
/// is not a stationarity certificate. Callback and numerical errors propagate.
///
/// ```mbt check
/// test {
///   let result = @constrained.mma(
///     x => {
///       value: x[0] * x[0],
///       gradient: [2.0 * x[0]],
///       constraints: {
///         equalities: [],
///         inequalities: [x[0] - 0.5],
///         equality_jacobian: [],
///         inequality_jacobian: [[1.0]],
///       },
///     },
///     [0.8],
///     [0.0],
///     [1.0],
///   )
///   assert_true(result.feasible)
///   assert_true(result.value < 0.26)
/// }
/// ```
pub fn mma(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step~ : Double = 0.25,
  step_tolerance~ : Double = 1.0e-8,
  feasibility_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  max_inner_iterations~ : Int32 = 40,
  max_dual_sweeps~ : Int32 = 100,
) -> MmaSolution raise {
  let result = ccsa_search(
    objective, initial, lower, upper, true, initial_step, step_tolerance, feasibility_tolerance,
    max_iterations, max_evaluations, max_inner_iterations, max_dual_sweeps,
  )
  {
    x: result.x,
    value: result.value,
    constraint_violation: result.constraint_violation,
    feasible: result.feasible,
    iterations: result.iterations,
    evaluations: result.evaluations,
    termination: result.termination,
  }
}
