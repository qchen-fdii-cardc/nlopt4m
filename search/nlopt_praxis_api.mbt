///|
/// NLopt-derived PRAXIS with a scalar initial step and an independent seeded
/// random stream. The original `praxis` methods are unchanged. Coordinate
/// tolerances are tested in the transformed coordinates used by NLopt.
/// The supplied absolute coordinate tolerance is common to all free
/// coordinates. NLopt does not check the initial evaluation against stop
/// conditions, and can exceed `max_evaluations` during quadratic extrapolation.
/// Random perturbation evaluations do not update the best point. Time limits,
/// cancellation and per-coordinate tolerances and weights are not supported;
/// `max_iterations` is an additional nlopt4m outer-loop limit. Non-finite
/// objective values and bound-transform overflow raise an error.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_ln_praxis(
///     x => (x[0] - 2.0) * (x[0] - 2.0),
///     [1.0],
///     [-10.0],
///     [10.0],
///     initial_step=1.0,
///     seed=42UL,
///     target_value=1.0e-8,
///   )
///   assert_true(result.value < 1.0e-8)
/// }
/// ```
pub fn nlopt_ln_praxis(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step~ : Double,
  seed~ : UInt64,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
) -> NloptPraxisSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  @support.validate_tolerance(step_tolerance)
  @support.validate_tolerance(value_tolerance)
  if !initial_step.is_finite() ||
    initial_step <= 0.0 ||
    initial.length() == 0 ||
    lower.length() != initial.length() ||
    upper.length() != initial.length() {
    raise OptimizeError::InvalidInput(
      "invalid PRAXIS dimensions or initial step",
    )
  }
  let axes : Array[Int32] = []
  for i in 0..<initial.length() {
    if !initial[i].is_finite() ||
      lower[i].is_nan() ||
      upper[i].is_nan() ||
      lower[i] > initial[i] ||
      initial[i] > upper[i] {
      raise OptimizeError::InvalidInput(
        "invalid PRAXIS initial point or bounds",
      )
    }
    if lower[i] < upper[i] {
      axes.push(i)
    }
  }
  if axes.is_empty() {
    return {
      x: initial.to_owned(),
      value: value_only(objective, initial),
      iterations: 0,
      evaluations: 1,
      termination: FixedDomain,
    }
  }
  let transformed = [
    for axis in axes => {
      @nlopt_praxis.inverse_bound(initial[axis], lower[axis], upper[axis])
    }
  ]
  if transformed.any(coordinate => !coordinate.is_finite()) {
    raise OptimizeError::NumericalFailure(
      "PRAXIS bound transformation overflow",
    )
  }
  let run : NloptPraxisRun = {
    objective,
    original: initial.to_owned(),
    lower: lower.to_owned(),
    upper: upper.to_owned(),
    axes,
    random: @rng.nlopt_mt19937(seed),
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    best: transformed.copy(),
    best_value: 0.0,
    previous_best: transformed.copy(),
    previous_value: 0.0,
    evaluations: 0,
    iterations: 0,
    termination: Success,
  }
  run.run(transformed, initial_step) catch {
    NloptPraxisStop => ()
    error => raise error
  }
  {
    x: run.bounded(run.best[:]),
    value: run.best_value,
    iterations: run.iterations,
    evaluations: run.evaluations,
    termination: run.termination,
  }
}
