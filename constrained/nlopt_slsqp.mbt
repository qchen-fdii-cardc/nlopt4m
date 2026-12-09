// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c and src/util/stop.c.
// The corresponding BSD and MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived SLSQP search stopped.
#derive(Debug, Eq)
pub(all) enum NloptSlsqpTermination {
  Success
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
  RoundoffLimited
  Incompatible
  SubproblemIterationLimit
  IterationLimit
}

///|
/// The point selected by NLopt-derived SLSQP, which may be infeasible.
#derive(Debug)
pub(all) struct NloptSlsqpSolution {
  x : Array[Double]
  value : Double
  constraint_violation : Double
  feasible : Bool
  evaluations : Int32
  iterations : Int32
  termination : NloptSlsqpTermination
}

///|
/// NLopt 2.11.0-derived `NLOPT_LD_SLSQP`, independent of
/// `sqp_with_restoration`. Equalities use `h(x)=0` and inequalities use
/// `g(x)>=0`. Constraint counts must stay constant. The returned point may
/// be infeasible; tolerances affect feasibility reporting and selection.
///
/// The callback supplies values and derivatives on every invocation, even
/// when the C routine would request values only. Nonfinite values are
/// rejected. Time limits, forced stops and weighted coordinate tolerances are
/// not supported. Callback errors propagate. `target_value` is strict.
///
/// ```mbt check
/// test {
///   let result = @constrained.nlopt_ld_slsqp(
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
///     equality_count=0,
///     inequality_count=1,
///     max_evaluations=5,
///   )
///   assert_true(result.feasible)
///   assert_true((result.x[0] - 1.0).abs() < 1.0e-12)
/// }
/// ```
pub fn nlopt_ld_slsqp(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  equality_count~ : Int32,
  inequality_count~ : Int32,
  constraint_tolerance~ : Double = 0.0,
  equality_tolerances? : Array[Double],
  inequality_tolerances? : Array[Double],
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  value_tolerance? : @common.Tolerance,
) -> NloptSlsqpSolution raise {
  let n = initial.length()
  if equality_count < 0 ||
    inequality_count < 0 ||
    equality_count > n ||
    equality_count.to_int64() + inequality_count.to_int64() > 2147483647L ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid SLSQP constraint options")
  }
  @support.validate_tolerance(step_tolerance)
  @support.validate_tolerance(value_tolerance)
  if absolute_step_tolerances is Some(values) &&
    (
      values.length() != n ||
      values.any(value => !value.is_finite() || value < 0.0) ||
      (step_tolerance is Some(tolerance) && tolerance.absolute > 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid SLSQP coordinate tolerances")
  }
  let equality_tol = match equality_tolerances {
    Some(values) => values.copy()
    None => Array::make(equality_count, constraint_tolerance)
  }
  let inequality_tol = match inequality_tolerances {
    Some(values) => values.copy()
    None => Array::make(inequality_count, constraint_tolerance)
  }
  if equality_tol.length() != equality_count ||
    inequality_tol.length() != inequality_count ||
    equality_tol.any(value => !value.is_finite() || value < 0.0) ||
    inequality_tol.any(value => !value.is_finite() || value < 0.0) {
    raise OptimizeError::InvalidInput("invalid SLSQP constraint tolerances")
  }
  let tolerances = equality_tol.copy()
  for tolerance in inequality_tol {
    tolerances.push(tolerance)
  }
  let step_absolute = match absolute_step_tolerances {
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
  let result = @nlopt_slsqp.minimize(
    x => {
      let state = constrained_evaluate(
        objective,
        x,
        Some((equality_count, inequality_count)),
      )
      let values = state.constraints.equalities.copy()
      for value in state.constraints.inequalities {
        values.push(value)
      }
      let jacobian = [
        for i in 0..<n => {
          let column = [
            for row in state.constraints.equality_jacobian => row[i]
          ]
          for row in state.constraints.inequality_jacobian {
            column.push(row[i])
          }
          column
        }
      ]
      {
        value: state.value,
        constraints: values,
        gradient: Some(state.gradient),
        jacobian: Some(jacobian),
      }
    },
    initial,
    lower,
    upper,
    equality_count,
    tolerances,
    max_evaluations,
    target_value,
    match value_tolerance {
      Some(t) => t.relative
      None => 0.0
    },
    match value_tolerance {
      Some(t) => t.absolute
      None => 0.0
    },
    match step_tolerance {
      Some(t) => t.relative
      None => 0.0
    },
    step_absolute,
  )
  let termination : NloptSlsqpTermination = match result.stop {
    Success => Success
    StopValue => StopValue
    FunctionTolerance => FunctionTolerance
    ParameterTolerance => ParameterTolerance
    EvaluationLimit => EvaluationLimit
    RoundoffLimited => RoundoffLimited
    Incompatible => Incompatible
    SubproblemIterationLimit => SubproblemIterationLimit
    IterationLimit => IterationLimit
  }
  {
    x: result.point,
    value: result.value,
    constraint_violation: result.constraint_violation,
    feasible: result.feasible,
    evaluations: result.evaluations,
    iterations: result.iterations,
    termination,
  }
}
