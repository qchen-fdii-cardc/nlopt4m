///|
/// Termination of NLopt-derived MLSL with SLSQP local searches.
#derive(Debug, Eq)
pub(all) enum NloptMlslSlsqpTermination {
  StopValue
  FixedDomain
  IterationLimit
  EvaluationLimit
  LocalFailure(@constrained.NloptSlsqpTermination)
}

///|
/// Best point sampled or returned by a successful local search.
#derive(Debug)
pub(all) struct NloptMlslSlsqpSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  local_searches : Int32
  termination : NloptMlslSlsqpTermination
}

///|
/// NLopt-derived random or Sobol MLSL with SLSQP local search.
/// Set `sobol=true` for the low-discrepancy variant. The combined callback
/// supplies a value and gradient even for sampling, where NLopt requests only
/// a value. Finite boxes are required. The stream, budget, tolerances and
/// iteration limit follow `nlopt_gn_mlsl`; time limits and cancellation are
/// unsupported. The local step tolerance must be nonzero. Local failures stop
/// the search and are reported explicitly; like NLopt, the returned point is
/// the best from the start of the current sampling round, not later samples.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_mlsl_slsqp(
///     x => ((x[0] - 0.2) * (x[0] - 0.2), [2.0 * (x[0] - 0.2)]),
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     local_step_tolerance={ absolute: 0.0, relative: 0.05, },
///     max_evaluations=50,
///   )
///   assert_true(result.value < 1.0e-8)
/// }
/// ```
pub fn nlopt_mlsl_slsqp(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  local_step_tolerance~ : @common.Tolerance,
  seed~ : UInt64 = 0UL,
  sobol~ : Bool = false,
  population_size~ : Int32 = 0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  local_value_tolerance? : @common.Tolerance,
) -> NloptMlslSlsqpSolution raise {
  @support.validate_tolerance(Some(local_step_tolerance))
  if local_step_tolerance.absolute == 0.0 &&
    local_step_tolerance.relative == 0.0 {
    raise OptimizeError::InvalidInput("MLSL local tolerance must be positive")
  }
  let (result, failure) = nlopt_mlsl(
    x => {
      let (value, _, _) = @support.evaluate(objective, x)
      value
    },
    initial,
    lower,
    upper,
    seed~,
    local_step_tolerance~,
    local_solver=NelderMead,
    population_size~,
    max_iterations~,
    max_evaluations~,
    target_value?,
    local_value_tolerance?,
    sobol~,
    gradient_objective=Some(objective),
  )
  let termination : NloptMlslSlsqpTermination = if failure is Some(reason) {
    LocalFailure(reason)
  } else {
    match result.termination {
      StopValue => StopValue
      EvaluationLimit => EvaluationLimit
      IterationLimit => IterationLimit
      FixedDomain => FixedDomain
    }
  }
  {
    x: result.x,
    value: result.value,
    iterations: result.iterations,
    evaluations: result.evaluations,
    local_searches: result.local_searches,
    termination,
  }
}
