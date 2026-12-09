///|
/// Result of an original DIRECT search with inequality or hidden constraints.
/// `value` is absent if no feasible point was found in a non-fixed domain. For
/// an all-fixed domain, `value` is the objective result (even if non-finite);
/// NLopt evaluates no constraints, so feasibility may be unknown.
#derive(Debug)
pub(all) struct NloptOrigDirectConstrainedSolution {
  x : Array[Double]
  value : Double?
  feasible : Bool
  feasibility_known : Bool
  iterations : Int32
  evaluations : Int32
  termination : NloptDirectTermination
}

///|
/// Original DIRECT with inequality constraints `g(x) >= 0`.
///
/// The objective is evaluated first. A non-finite objective marks the point
/// undefined and skips the constraints; otherwise constraints are evaluated in
/// order until one is negative. Constraint values must be finite. As in NLopt's
/// original-DIRECT wrapper, inequality tolerances are not applied. At most 32
/// free dimensions are supported. The evaluation budget can be extended until
/// a feasible point is found; `max_iterations` remains a hard round limit.
/// All-fixed domains evaluate only the objective, and feasibility is unknown
/// when constraints exist. Other restrictions match `nlopt_gn_orig_direct`.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_orig_direct_constrained(
///     x => x[0] * x[0],
///     [x => x[0] - 0.5],
///     [-1.0],
///     [1.0],
///     max_evaluations=20,
///   )
///   assert_true(result.feasible)
/// }
/// ```
pub fn nlopt_gn_orig_direct_constrained(
  objective : (ArrayView[Double]) -> Double raise,
  constraints : ArrayView[(ArrayView[Double]) -> Double raise],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  relative_step_tolerance~ : Double = 0.0,
  sigma_relative_tolerance~ : Double = 0.0,
) -> NloptOrigDirectConstrainedSolution raise {
  nlopt_orig_direct_constrained_impl(
    objective, constraints, lower, upper, false, max_iterations, max_evaluations,
    target_value, relative_step_tolerance, sigma_relative_tolerance,
  )
}

///|
/// Locally biased original DIRECT with the constraints and limitations of
/// `nlopt_gn_orig_direct_constrained`.
pub fn nlopt_gn_orig_direct_l_constrained(
  objective : (ArrayView[Double]) -> Double raise,
  constraints : ArrayView[(ArrayView[Double]) -> Double raise],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  relative_step_tolerance~ : Double = 0.0,
  sigma_relative_tolerance~ : Double = 0.0,
) -> NloptOrigDirectConstrainedSolution raise {
  nlopt_orig_direct_constrained_impl(
    objective, constraints, lower, upper, true, max_iterations, max_evaluations,
    target_value, relative_step_tolerance, sigma_relative_tolerance,
  )
}

///|
fn nlopt_orig_direct_constrained_impl(
  objective : (ArrayView[Double]) -> Double raise,
  constraints : ArrayView[(ArrayView[Double]) -> Double raise],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  locally_biased : Bool,
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
  relative_step_tolerance : Double,
  sigma_relative_tolerance : Double,
) -> NloptOrigDirectConstrainedSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  if !relative_step_tolerance.is_finite() ||
    relative_step_tolerance < 0.0 ||
    !sigma_relative_tolerance.is_finite() ||
    sigma_relative_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid original DIRECT step tolerance")
  }
  let (lo, hi, widths) = validate_box(lower, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.length() > 32 {
    raise OptimizeError::InvalidInput(
      "original DIRECT supports at most 32 free dimensions",
    )
  }
  if axes.is_empty() {
    let value = objective(lo)
    let known = constraints.is_empty() && value.is_finite()
    return {
      x: lo.copy(),
      value: Some(value),
      feasible: known,
      feasibility_known: known,
      iterations: 0,
      evaluations: 1,
      termination: FixedDomain,
    }
  }
  let free_lower = axes.map(axis => lo[axis])
  let free_upper = axes.map(axis => hi[axis])
  let result = @nlopt_orig_direct.minimize_with_feasibility(
    free => {
      let full = lo.copy()
      for i, axis in axes {
        full[axis] = free[i]
      }
      let value = objective(full)
      let mut feasible = value.is_finite()
      if feasible {
        for constraint in constraints {
          let constraint_value = constraint(full)
          if !constraint_value.is_finite() {
            raise OptimizeError::InvalidEvaluation(
              "non-finite original DIRECT constraint",
            )
          }
          if constraint_value < 0.0 {
            feasible = false
            break
          }
        }
      }
      (value, feasible)
    },
    free_lower,
    free_upper,
    locally_biased~,
    max_evaluations~,
    max_iterations~,
    target_value?,
    relative_step_tolerance~,
    sigma_relative_tolerance~,
  )
  let x = lo.copy()
  for i, axis in axes {
    x[axis] = result.x[i]
  }
  {
    x,
    value: if result.feasible {
      Some(result.value)
    } else {
      None
    },
    feasible: result.feasible,
    feasibility_known: true,
    iterations: result.iterations,
    evaluations: result.evaluations,
    termination: match result.stop {
      EvaluationLimit => EvaluationLimit
      IterationLimit => IterationLimit
      StopValue => StopValue
      ParameterTolerance => ParameterTolerance
    },
  }
}
