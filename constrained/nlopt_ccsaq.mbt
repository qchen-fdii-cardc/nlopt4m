// Adapted from NLopt 2.11.0 src/algs/mma/ccsa_quadratic.c and src/api/optimize.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived CCSAQ search stopped.
#derive(Debug, Eq)
pub(all) enum NloptCcsaqTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
}

///|
/// The point selected by NLopt-derived CCSAQ, which can be infeasible.
#derive(Debug)
pub(all) struct NloptCcsaqSolution {
  x : Array[Double]
  value : Double
  constraint_violation : Double
  feasible : Bool
  evaluations : Int32
  termination : NloptCcsaqTermination
}

///|
/// NLopt 2.11.0-derived `NLOPT_LD_CCSAQ`, independent of `ccsaq`.
/// The combined callback supplies gradients and inequalities `g(x) >= 0`;
/// equality constraints and nonfinite callback data are rejected.
/// `inequality_count` must stay constant. The returned point may be
/// infeasible; tolerances govern reported feasibility and trial acceptance.
///
/// The default recursive MMA dual optimizer and default model parameters are
/// used. This implementation does not support NLopt's preconditioners,
/// optional CCSAQ parameters, time limits, cancellation, or weighted
/// coordinate tolerances. Callback errors and numerical failures propagate.
///
/// ```mbt check
/// test {
///   let result = @constrained.nlopt_ld_ccsaq(
///     x => {
///       value: x[0] * x[0],
///       gradient: [2.0 * x[0]],
///       constraints: {
///         equalities: [],
///         inequalities: [x[0] - 1.0],
///         equality_jacobian: [],
///         inequality_jacobian: [[1.0]],
///       },
///     },
///     [1.5],
///     [0.0],
///     [2.0],
///     inequality_count=1,
///     constraint_tolerance=1.0e-6,
///     step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
///   )
///   assert_true(result.feasible)
///   assert_true((result.x[0] - 1.0).abs() < 1.0e-4)
/// }
/// ```
pub fn nlopt_ld_ccsaq(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  inequality_count~ : Int32,
  constraint_tolerance~ : Double = 0.0,
  inequality_tolerances? : Array[Double],
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  value_tolerance? : @common.Tolerance,
) -> NloptCcsaqSolution raise {
  let result = nlopt_ccsa_search(
    objective,
    initial,
    lower,
    upper,
    inequality_count~,
    constraint_tolerance~,
    inequality_tolerances?,
    max_evaluations~,
    target_value?,
    step_tolerance?,
    absolute_step_tolerances?,
    value_tolerance?,
    quadratic=true,
  )
  let termination : NloptCcsaqTermination = match result.termination {
    StopValue => StopValue
    FunctionTolerance => FunctionTolerance
    ParameterTolerance => ParameterTolerance
    EvaluationLimit => EvaluationLimit
  }
  {
    x: result.x,
    value: result.value,
    constraint_violation: result.constraint_violation,
    feasible: result.feasible,
    evaluations: result.evaluations,
    termination,
  }
}
