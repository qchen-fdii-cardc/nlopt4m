// Adapted from NLopt 2.11.0 src/algs/mma/mma.c and src/api/optimize.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived MMA search stopped.
#derive(Debug, Eq)
pub(all) enum NloptMmaTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
}

///|
/// The point selected by NLopt-derived MMA, which can be infeasible.
#derive(Debug)
pub(all) struct NloptMmaSolution {
  x : Array[Double]
  value : Double
  constraint_violation : Double
  feasible : Bool
  evaluations : Int32
  termination : NloptMmaTermination
}

///|
fn nlopt_mma_termination(
  stop : @nlopt_mma.UnconstrainedStop,
) -> NloptMmaTermination {
  match stop {
    StopValue => StopValue
    FunctionTolerance => FunctionTolerance
    ParameterTolerance => ParameterTolerance
    EvaluationLimit => EvaluationLimit
  }
}

///|
/// NLopt 2.11.0-derived `NLOPT_LD_MMA`, independent of `mma`.
/// The callback supplies objective and constraint gradients, with inequalities
/// `g(x) >= 0` and no equalities. `inequality_count` must stay constant.
/// The selected point need not be feasible; tolerances govern reported
/// feasibility and NLopt's trial acceptance, not the raw violation.
///
/// The default recursive MMA dual optimizer and default model parameters are
/// used. Time limits, cancellation, weighted coordinate tolerances and NLopt's
/// optional MMA tuning parameters are not supported. Callback errors
/// propagate. Unlike the C implementation's inactive-NaN convention, this API
/// rejects nonfinite callback values and gradients.
///
/// ```mbt check
/// test {
///   let result = @constrained.nlopt_ld_mma(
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
///     [0.0],
///     [-2.0],
///     [2.0],
///     inequality_count=1,
///     max_evaluations=2,
///   )
///   assert_true(result.feasible)
///   assert_true((result.x[0] - 1.0).abs() < 1.0e-12)
/// }
/// ```
pub fn nlopt_ld_mma(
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
) -> NloptMmaSolution raise {
  nlopt_ccsa_search(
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
    quadratic=false,
  )
}

///|
fn nlopt_ccsa_search(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  inequality_count~ : Int32,
  constraint_tolerance~ : Double,
  inequality_tolerances? : Array[Double],
  max_evaluations~ : Int32,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  value_tolerance? : @common.Tolerance,
  quadratic~ : Bool,
) -> NloptMmaSolution raise {
  let n = initial.length()
  if inequality_count < 0 ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid CCSA constraint options")
  }
  @support.validate_tolerance(step_tolerance)
  @support.validate_tolerance(value_tolerance)
  if absolute_step_tolerances is Some(values) &&
    (
      values.length() != n ||
      values.any(value => !value.is_finite() || value < 0.0) ||
      (step_tolerance is Some(tolerance) && tolerance.absolute > 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid CCSA coordinate tolerances")
  }
  let tolerances = match inequality_tolerances {
    Some(values) => values.copy()
    None => Array::make(inequality_count, constraint_tolerance)
  }
  if tolerances.length() != inequality_count ||
    tolerances.any(value => !value.is_finite() || value < 0.0) {
    raise OptimizeError::InvalidInput("invalid CCSA constraint tolerances")
  }
  let ftol_relative = match value_tolerance {
    Some(tolerance) => tolerance.relative
    None => 0.0
  }
  let ftol_absolute = match value_tolerance {
    Some(tolerance) => tolerance.absolute
    None => 0.0
  }
  let xtol_relative = match step_tolerance {
    Some(tolerance) => tolerance.relative
    None => 0.0
  }
  let xtol_absolute = match absolute_step_tolerances {
    Some(values) => values
    None =>
      Array::make(
        n,
        match step_tolerance {
          Some(tolerance) => tolerance.absolute
          None => 0.0
        },
      )
  }
  if inequality_count == 0 {
    let result = @nlopt_mma.unconstrained_minimize(
      initial,
      lower,
      upper,
      x => {
        let state = constrained_evaluate(objective, x, Some((0, 0)))
        (state.value, state.gradient)
      },
      max_evaluations~,
      stop_value?=target_value,
      ftol_relative~,
      ftol_absolute~,
      xtol_relative~,
      xtol_absolute~,
      quadratic~,
    )
    return {
      x: result.point,
      value: result.value,
      constraint_violation: 0.0,
      feasible: true,
      evaluations: result.evaluations,
      termination: nlopt_mma_termination(result.stop),
    }
  }
  let result = @nlopt_mma.constrained_minimize(
    initial,
    lower,
    upper,
    tolerances,
    x => {
      let state = constrained_evaluate(
        objective,
        x,
        Some((0, inequality_count)),
      )
      {
        objective: state.value,
        gradient: state.gradient,
        constraints: [
          for value in state.constraints.inequalities => -value
        ],
        constraint_gradients: [
          for row in state.constraints.inequality_jacobian => {
            [
              for value in row => -value
            ]
          }
        ],
      }
    },
    max_evaluations~,
    stop_value?=target_value,
    ftol_relative~,
    ftol_absolute~,
    xtol_relative~,
    xtol_absolute~,
    quadratic~,
  )
  let mut violation = 0.0
  let mut feasible = true
  for i, constraint in result.sample.constraints {
    violation = violation.max(constraint)
    feasible = feasible && constraint <= tolerances[i]
  }
  {
    x: result.point,
    value: result.sample.objective,
    constraint_violation: violation,
    feasible,
    evaluations: result.evaluations,
    termination: nlopt_mma_termination(result.stop),
  }
}
