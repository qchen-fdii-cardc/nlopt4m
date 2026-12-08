// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c and src/api/optimize.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived BOBYQA search stopped.
#derive(Debug, Eq)
pub(all) enum NloptBobyqaTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
  Roundoff
}

///|
/// Result of an NLopt-derived BOBYQA search. A limit or roundoff stop does not
/// certify convergence.
#derive(Debug)
pub(all) struct NloptBobyqaSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  termination : NloptBobyqaTermination
}

///|
/// Minimize a value-only objective with NLopt 2.11.0-derived `LN_BOBYQA`.
/// This implementation is separate from `quadratic_search`. Fixed axes are
/// removed before solving; a fully fixed box is evaluated once. Free bounds
/// must be at least twice the scaled initial radius apart.
///
/// The target is reached when the objective is strictly less than it.
/// `max_iterations` is an additional nlopt4m limit. Coordinate tolerances are
/// converted to a final trust-region radius as in NLopt. Time limits,
/// cancellation and weighted tolerances are not supported. Callback errors
/// propagate, and nonfinite callback values and numerical overflow raise.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_ln_bobyqa(
///     x => (x[0] - 0.25) * (x[0] - 0.25) + (x[1] + 0.5) * (x[1] + 0.5),
///     [1.0, 0.0],
///     [-2.0, -2.0],
///     [2.0, 2.0],
///     [0.5, 0.5],
///     step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
///   )
///   assert_true((result.x[0] - 0.25).abs() < 1.0e-4)
///   assert_true((result.x[1] + 0.5).abs() < 1.0e-4)
/// }
/// ```
pub fn nlopt_ln_bobyqa(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_steps : ArrayView[Double],
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  value_tolerance? : @common.Tolerance,
) -> NloptBobyqaSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    initial_steps.length() != n ||
    max_iterations == 0 {
    raise OptimizeError::InvalidInput("invalid BOBYQA dimensions or options")
  }
  nlopt_validate_tolerances(
    n,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    None,
    "BOBYQA",
  )
  let axes : Array[Int32] = []
  for i in 0..<n {
    if !initial[i].is_finite() ||
      lower[i].is_nan() ||
      upper[i].is_nan() ||
      lower[i] > initial[i] ||
      initial[i] > upper[i] ||
      !initial_steps[i].is_finite() ||
      initial_steps[i] == 0.0 {
      raise OptimizeError::InvalidInput(
        "invalid BOBYQA initial point or bounds",
      )
    }
    if lower[i] < upper[i] {
      axes.push(i)
    }
  }
  if axes.is_empty() {
    let value = objective(initial)
    if !value.is_finite() {
      raise OptimizeError::NumericalFailure("invalid BOBYQA objective value")
    }
    return {
      x: initial.to_owned(),
      value,
      iterations: 0,
      evaluations: 1,
      termination: FixedDomain,
    }
  }
  let relative = match step_tolerance {
    Some(tolerance) => tolerance.relative
    None => 0.0
  }
  let common_absolute = match step_tolerance {
    Some(tolerance) => tolerance.absolute
    None => 0.0
  }
  let absolute = [
    for axis in axes => {
      match absolute_step_tolerances {
        Some(values) => values[axis]
        None => common_absolute
      }
    }
  ]
  let scaled = @nlopt_bobyqa.scale_problem(
    [
      for axis in axes => initial[axis]
    ],
    [
      for axis in axes => lower[axis]
    ],
    [
      for axis in axes => upper[axis]
    ],
    [
      for axis in axes => initial_steps[axis]
    ],
    relative,
    absolute,
  )
  let free = axes.length().to_int64()
  if free * 2L + 1L > 2147483647L {
    raise OptimizeError::InvalidInput("too many BOBYQA coordinates")
  }
  let result = @nlopt_bobyqa.solve(
    scaled,
    (free * 2L + 1L).to_int(),
    x => {
      let actual = initial.to_owned()
      for i, axis in axes {
        actual[axis] = (x[i] * scaled.scales[i])
          .max(lower[axis])
          .min(upper[axis])
      }
      if actual.any(value => !value.is_finite()) {
        raise OptimizeError::NumericalFailure("BOBYQA coordinate overflow")
      }
      objective(actual)
    },
    max_evaluations,
    max_iterations,
    target_value,
    value_tolerance,
  )
  let point = initial.to_owned()
  for i, axis in axes {
    point[axis] = (result.point[i] * scaled.scales[i])
      .max(lower[axis])
      .min(upper[axis])
  }
  if point.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("BOBYQA coordinate overflow")
  }
  let termination : NloptBobyqaTermination = match result.stop {
    @nlopt_bobyqa.SolverStop::StopValue => StopValue
    @nlopt_bobyqa.SolverStop::FunctionTolerance => FunctionTolerance
    @nlopt_bobyqa.SolverStop::ParameterTolerance => ParameterTolerance
    @nlopt_bobyqa.SolverStop::IterationLimit => IterationLimit
    @nlopt_bobyqa.SolverStop::EvaluationLimit => EvaluationLimit
    @nlopt_bobyqa.SolverStop::Roundoff => Roundoff
  }
  {
    x: point,
    value: result.value,
    iterations: result.iterations,
    evaluations: result.evaluations,
    termination,
  }
}
