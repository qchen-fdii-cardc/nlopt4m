// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c and src/api/optimize.c.
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived NEWUOA search stopped.
#derive(Debug, Eq)
pub(all) enum NloptNewuoaTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
  Success
}

///|
/// Result of an NLopt-derived NEWUOA search.
#derive(Debug)
pub(all) struct NloptNewuoaSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  termination : NloptNewuoaTermination
}

///|
fn run_nlopt_newuoa(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double]?,
  upper : ArrayView[Double]?,
  initial_steps : ArrayView[Double],
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
  step_tolerance : @common.Tolerance?,
  absolute_step_tolerances : Array[Double]?,
  value_tolerance : @common.Tolerance?,
) -> NloptNewuoaSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let n = initial.length()
  if n == 0 || initial_steps.length() != n || max_iterations == 0 {
    raise OptimizeError::InvalidInput("invalid NEWUOA dimensions or limits")
  }
  nlopt_validate_tolerances(
    n,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    None,
    "NEWUOA",
  )
  let axes : Array[Int32] = []
  for i in 0..<n {
    if !initial[i].is_finite() ||
      !initial_steps[i].is_finite() ||
      initial_steps[i] == 0.0 {
      raise OptimizeError::InvalidInput("invalid NEWUOA initial point or step")
    }
    match (lower, upper) {
      (None, None) => axes.push(i)
      (Some(lb), Some(ub)) => {
        if lb.length() != n ||
          ub.length() != n ||
          lb[i].is_nan() ||
          ub[i].is_nan() ||
          initial[i] < lb[i] ||
          initial[i] > ub[i] {
          raise OptimizeError::InvalidInput("invalid NEWUOA bounds")
        }
        if lb[i] < ub[i] {
          axes.push(i)
        }
      }
      _ => raise OptimizeError::InvalidInput("incomplete NEWUOA bounds")
    }
  }
  if axes.is_empty() {
    let value = objective(initial)
    if !value.is_finite() {
      raise OptimizeError::NumericalFailure("invalid NEWUOA objective value")
    }
    return {
      x: initial.to_owned(),
      value,
      iterations: 0,
      evaluations: 1,
      termination: FixedDomain,
    }
  }
  let free = axes.length().to_int64()
  if free < 2L || free * 2L + 1L > 2147483647L {
    raise OptimizeError::InvalidInput(
      "NEWUOA requires at least two free coordinates",
    )
  }
  let mut radius = initial_steps[axes[0]].abs()
  for axis in axes {
    radius = radius.min(initial_steps[axis].abs())
  }
  let mut final_radius = match step_tolerance {
    None => 0.0
    Some(tolerance) => (tolerance.relative * radius).max(tolerance.absolute)
  }
  if absolute_step_tolerances is Some(tolerances) {
    for axis in axes {
      final_radius = final_radius.max(tolerances[axis])
    }
  }
  if !final_radius.is_finite() {
    raise OptimizeError::NumericalFailure("NEWUOA final radius overflow")
  }
  let free_lower = match lower {
    None => None
    Some(lb) => Some([ for axis in axes => lb[axis] ])
  }
  let free_upper = match upper {
    None => None
    Some(ub) => Some([ for axis in axes => ub[axis] ])
  }
  let result = @nlopt_newuoa.solve(
    [
      for axis in axes => initial[axis]
    ],
    (2L * free + 1L).to_int(),
    radius,
    final_radius,
    free_lower.map(array => array[:]),
    free_upper.map(array => array[:]),
    x => {
      let actual = initial.to_owned()
      for i, axis in axes {
        actual[axis] = x[i]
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
    point[axis] = result.point[i]
  }
  let termination : NloptNewuoaTermination = match result.stop {
    @nlopt_newuoa.SolverStop::StopValue => StopValue
    @nlopt_newuoa.SolverStop::FunctionTolerance => FunctionTolerance
    @nlopt_newuoa.SolverStop::ParameterTolerance => ParameterTolerance
    @nlopt_newuoa.SolverStop::EvaluationLimit => EvaluationLimit
    @nlopt_newuoa.SolverStop::IterationLimit => IterationLimit
    @nlopt_newuoa.SolverStop::Success => Success
  }
  {
    x: point,
    value: result.value,
    evaluations: result.evaluations,
    iterations: result.iterations,
    termination,
  }
}

///|
/// Minimize a value-only objective with NLopt-derived `LN_NEWUOA`.
/// The initial radius is the smallest absolute initial step. At least two
/// coordinates are required. The target comparison is strict; time limits,
/// cancellation and weighted tolerances are not supported.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_ln_newuoa(
///     x => (x[0] - 0.25) * (x[0] - 0.25) + (x[1] + 0.5) * (x[1] + 0.5),
///     [1.0, 0.0],
///     [0.5, 0.5],
///     step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
///   )
///   assert_true((result.x[0] - 0.25).abs() < 1.0e-4)
///   assert_true((result.x[1] + 0.5).abs() < 1.0e-4)
/// }
/// ```
pub fn nlopt_ln_newuoa(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  initial_steps : ArrayView[Double],
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  value_tolerance? : @common.Tolerance,
) -> NloptNewuoaSolution raise {
  run_nlopt_newuoa(
    objective,
    initial,
    None,
    None,
    initial_steps,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    absolute_step_tolerances,
    value_tolerance,
  )
}

///|
/// Minimize with NLopt-derived `LN_NEWUOA_BOUND`. Fixed coordinates are
/// removed before optimization, and a fully fixed box is evaluated once.
/// At least two free coordinates are required otherwise.
/// As in NLopt 2.11.0, initialization clips objective inputs but retains
/// unclipped interpolation displacements. In a narrow box, a stop may return
/// an out-of-bounds point whose value was evaluated at a clipped point.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_ln_newuoa_bound(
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
pub fn nlopt_ln_newuoa_bound(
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
) -> NloptNewuoaSolution raise {
  run_nlopt_newuoa(
    objective,
    initial,
    Some(lower),
    Some(upper),
    initial_steps,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    absolute_step_tolerances,
    value_tolerance,
  )
}
