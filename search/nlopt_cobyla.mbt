// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c and src/api/optimize.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived COBYLA search stopped.
#derive(Debug, Eq)
pub(all) enum NloptCobylaTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
  Roundoff
}

///|
/// Result selected by NLopt-derived COBYLA. `violation` is the maximum raw
/// constraint violation, including bounds. `feasible` applies the supplied
/// constraint tolerances. An infeasible result is possible.
#derive(Debug)
pub(all) struct NloptCobylaSolution {
  x : Array[Double]
  value : Double
  violation : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : NloptCobylaTermination
}

///|
/// NLopt 2.11.0-derived `NLOPT_LN_COBYLA`, independent of `cobyla`.
/// The callback uses nlopt4m's `g(x) >= 0` convention. Constraint counts
/// must remain constant and per-constraint tolerances, if supplied, must match
/// those counts. The initial steps may have unequal magnitudes or signs.
///
/// COBYLA converts coordinate tolerances into a final scaled trust-region
/// radius. The target is reached only when the objective is strictly less
/// than it and all constraints satisfy their tolerances. As in NLopt, a
/// problem without user constraints returns the best objective evaluation;
/// a constrained problem returns the point selected by COBYLA. Fixed axes
/// are removed before solving. For a fully fixed box the callback is called
/// once and the result is `FixedDomain`.
///
/// `max_iterations` is an additional nlopt4m limit. Time limits, cancellation
/// and weighted coordinate tolerances are not supported. Callback errors
/// propagate; nonfinite callback values and numerical overflow raise errors.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_ln_cobyla(
///     x => { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], },
///     [1.0],
///     [-2.0],
///     [2.0],
///     [0.5],
///     equality_count=0,
///     inequality_count=1,
///     step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
///   )
///   assert_true(result.feasible)
///   assert_true((result.x[0] - 0.5).abs() < 1.0e-4)
/// }
/// ```
pub fn nlopt_ln_cobyla(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_steps : ArrayView[Double],
  equality_count~ : Int32,
  inequality_count~ : Int32,
  constraint_tolerance~ : Double = 0.0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  equality_tolerances? : Array[Double],
  inequality_tolerances? : Array[Double],
  step_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  value_tolerance? : @common.Tolerance,
) -> NloptCobylaSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    initial_steps.length() != n ||
    equality_count < 0 ||
    inequality_count < 0 ||
    max_iterations == 0 ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid COBYLA dimensions or options")
  }
  nlopt_validate_tolerances(
    n,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    None,
    "COBYLA",
  )
  let eq_tol = match equality_tolerances {
    Some(values) => values.copy()
    None => Array::make(equality_count, constraint_tolerance)
  }
  let ineq_tol = match inequality_tolerances {
    Some(values) => values.copy()
    None => Array::make(inequality_count, constraint_tolerance)
  }
  if eq_tol.length() != equality_count ||
    ineq_tol.length() != inequality_count ||
    eq_tol.any(value => !value.is_finite() || value < 0.0) ||
    ineq_tol.any(value => !value.is_finite() || value < 0.0) {
    raise OptimizeError::InvalidInput("invalid COBYLA constraint tolerances")
  }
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
        "invalid COBYLA initial point or bounds",
      )
    }
    if lower[i] < upper[i] {
      axes.push(i)
    }
  }
  let counts = Some((equality_count, inequality_count))
  if axes.is_empty() {
    let (state, _) = checked_value_constraints(
      objective, initial, constraint_tolerance, counts,
    )
    let mut violation = 0.0
    let mut feasible = true
    for i, value in state.inequalities {
      violation = violation.max(-value)
      feasible = feasible && -value <= ineq_tol[i]
    }
    for i, value in state.equalities {
      violation = violation.max(value.abs())
      feasible = feasible && value.abs() <= eq_tol[i]
    }
    return {
      x: initial.to_owned(),
      value: state.value,
      violation,
      feasible,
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
  let scaled = @nlopt_cobyla.initial_simplex(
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
  let tolerances = ineq_tol.copy()
  for value in eq_tol {
    tolerances.push(value)
    tolerances.push(value)
  }
  for i in 0..<axes.length() {
    if scaled.lower[i].is_finite() {
      tolerances.push(0.0)
    }
    if scaled.upper[i].is_finite() {
      tolerances.push(0.0)
    }
  }
  let best_point : Ref[Array[Double]?] = Ref(None)
  let best_value = Ref(1.0 / 0.0)
  let unconstrained = equality_count == 0 && inequality_count == 0
  let result = @nlopt_cobyla.solve(
    scaled,
    x => {
      let actual = initial.to_owned()
      for i, axis in axes {
        let clamped = x[i].max(scaled.lower[i]).min(scaled.upper[i])
        actual[axis] = (clamped * scaled.scales[i])
          .max(lower[axis])
          .min(upper[axis])
      }
      if actual.any(value => !value.is_finite()) {
        raise OptimizeError::NumericalFailure("COBYLA coordinate overflow")
      }
      let (state, _) = checked_value_constraints(
        objective, actual, constraint_tolerance, counts,
      )
      if unconstrained && state.value < best_value.val {
        best_value.val = state.value
        best_point.val = Some(actual.copy())
      }
      let constraints = state.inequalities.copy()
      for value in state.equalities {
        constraints.push(value)
        constraints.push(-value)
      }
      for i in 0..<axes.length() {
        if scaled.lower[i].is_finite() {
          constraints.push(x[i] - scaled.lower[i])
        }
        if scaled.upper[i].is_finite() {
          constraints.push(scaled.upper[i] - x[i])
        }
      }
      constraints.push(state.value)
      constraints
    },
    tolerances,
    max_evaluations,
    max_iterations,
    target_value,
    value_tolerance,
  )
  let mut point = initial.to_owned()
  for i, axis in axes {
    point[axis] = (result.point[i] * scaled.scales[i])
      .max(lower[axis])
      .min(upper[axis])
  }
  let m = tolerances.length()
  let mut value = result.values[m]
  let mut violation = result.values[m + 1]
  let mut feasible = true
  for i in 0..<m {
    if -result.values[i] > tolerances[i] {
      feasible = false
    }
  }
  if unconstrained {
    guard best_point.val is Some(best) else {
      raise OptimizeError::NumericalFailure("COBYLA did not evaluate a point")
    }
    point = best
    value = best_value.val
    violation = 0.0
    feasible = true
  }
  let termination : NloptCobylaTermination = match result.stop {
    @nlopt_cobyla.SolverStop::StopValue => StopValue
    @nlopt_cobyla.SolverStop::FunctionTolerance => FunctionTolerance
    @nlopt_cobyla.SolverStop::ParameterTolerance => ParameterTolerance
    @nlopt_cobyla.SolverStop::IterationLimit => IterationLimit
    @nlopt_cobyla.SolverStop::EvaluationLimit => EvaluationLimit
    @nlopt_cobyla.SolverStop::Roundoff => Roundoff
  }
  {
    x: point,
    value,
    violation,
    feasible,
    iterations: result.iterations,
    evaluations: result.evaluations,
    termination,
  }
}
