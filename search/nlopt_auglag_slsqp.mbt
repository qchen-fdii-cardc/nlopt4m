// Adapted from NLopt 2.11.0 src/algs/auglag/auglag.c.
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
/// Termination of AUGLAG with an SLSQP subsidiary solver.
#derive(Debug, Eq)
pub(all) enum NloptAuglagSlsqpTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
  IterationLimit
  LocalFailure(@constrained.NloptSlsqpTermination)
}

///|
/// Selected point; `penalty` is the outer problem's unscaled violation sum.
#derive(Debug)
pub(all) struct NloptAuglagSlsqpSolution {
  x : Array[Double]
  value : Double
  penalty : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : NloptAuglagSlsqpTermination
}

///|
fn nlopt_auglag_gradient_evaluate(
  objective : (ArrayView[Double]) -> @constrained.ConstrainedEvaluation raise,
  x : ArrayView[Double],
  equalities : Int32,
  inequalities : Int32,
) -> @constrained.ConstrainedEvaluation raise {
  let state = objective(x)
  let c = state.constraints
  if !state.value.is_finite() ||
    state.gradient.length() != x.length() ||
    state.gradient.any(v => !v.is_finite()) ||
    c.equalities.length() != equalities ||
    c.inequalities.length() != inequalities ||
    c.equalities.any(v => !v.is_finite()) ||
    c.inequalities.any(v => !v.is_finite()) ||
    c.equality_jacobian.length() != equalities ||
    c.inequality_jacobian.length() != inequalities {
    raise OptimizeError::InvalidEvaluation("invalid AUGLAG callback")
  }
  for row in c.equality_jacobian {
    if row.length() != x.length() || row.any(v => !v.is_finite()) {
      raise OptimizeError::InvalidEvaluation("invalid AUGLAG equality Jacobian")
    }
  }
  for row in c.inequality_jacobian {
    if row.length() != x.length() || row.any(v => !v.is_finite()) {
      raise OptimizeError::InvalidEvaluation(
        "invalid AUGLAG inequality Jacobian",
      )
    }
  }
  state
}

///|
/// NLopt-derived AUGLAG with an explicitly selected SLSQP local solver.
/// `pass_inequalities_to_local=true` selects AUGLAG_EQ semantics: inequalities
/// are passed to SLSQP instead of included in the outer penalty. As in NLopt,
/// outer feasibility and penalty then consider only the penalized equalities.
/// Every combined callback supplies gradients and Jacobians, even for value-only
/// requests. Callbacks must be finite. Only finite boxes, a common constraint
/// tolerance and an explicit local step tolerance are supported; time limits,
/// cancellation and weighted tolerances are not. A local failure is returned
/// explicitly and the selected point may be infeasible. If the first local
/// search fails before any outer evaluation, the value and penalty are
/// infinite and no feasible point has been selected.
/// The outer evaluation can exceed the budget by one; if the initial outer
/// evaluation consumes the budget, NLopt runs the first local search without
/// an evaluation limit. `max_iterations` is an additional outer limit.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_auglag_slsqp(
///     x => {
///       value: x[0] * x[0],
///       gradient: [2.0 * x[0]],
///       constraints: {
///         equalities: [x[0] - 1.0],
///         inequalities: [],
///         equality_jacobian: [[1.0]],
///         inequality_jacobian: [],
///       },
///     },
///     [0.0],
///     [-2.0],
///     [2.0],
///     equality_count=1,
///     inequality_count=0,
///     local_step_tolerance={ absolute: 0.0, relative: 0.05, },
///     max_evaluations=20,
///   )
///   assert_true(result.evaluations > 0)
/// }
/// ```
pub fn nlopt_auglag_slsqp(
  objective : (ArrayView[Double]) -> @constrained.ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  equality_count~ : Int32,
  inequality_count~ : Int32,
  local_step_tolerance~ : @common.Tolerance,
  pass_inequalities_to_local~ : Bool = false,
  constraint_tolerance~ : Double = 0.0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  local_value_tolerance? : @common.Tolerance,
) -> NloptAuglagSlsqpSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  if max_iterations == 0 ||
    equality_count < 0 ||
    inequality_count < 0 ||
    equality_count.to_int64() + inequality_count.to_int64() > 2147483647L ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid gradient AUGLAG options")
  }
  @support.validate_tolerance(Some(local_step_tolerance))
  @support.validate_tolerance(local_value_tolerance)
  if local_step_tolerance.absolute == 0.0 &&
    local_step_tolerance.relative == 0.0 {
    raise OptimizeError::InvalidInput("AUGLAG local tolerance must be positive")
  }
  nlopt_validate_tolerances(
    initial.length(),
    step_tolerance,
    value_tolerance,
    None,
    None,
    "AUGLAG",
  )
  let (lo, hi, _) = validate_box(initial, lower, upper)
  let penalized_inequalities = if pass_inequalities_to_local {
    0
  } else {
    inequality_count
  }
  let local_inequalities = if pass_inequalities_to_local {
    inequality_count
  } else {
    0
  }
  let axes = [ for i in 0..<initial.length() => i ]
  let lambda = Array::make(equality_count, 0.0)
  let mu = Array::make(penalized_inequalities, 0.0)
  let mut evaluations = 0
  let mut best = initial.to_owned()
  let mut best_value = 1.0 / 0.0
  let mut best_penalty = 1.0 / 0.0
  let mut best_feasible = false
  let mut rho = 1.0
  let evaluate = x => {
    if evaluations == 2147483647 {
      raise OptimizeError::NumericalFailure("AUGLAG evaluation count overflow")
    }
    let result = nlopt_auglag_gradient_evaluate(
      objective, x, equality_count, inequality_count,
    )
    evaluations += 1
    result
  }
  if equality_count > 0 || penalized_inequalities > 0 {
    let state = evaluate(initial)
    let outer : ValueConstraints = {
      value: state.value,
      equalities: state.constraints.equalities,
      inequalities: if pass_inequalities_to_local {
        []
      } else {
        state.constraints.inequalities
      },
    }
    let (penalty, squared, feasible) = nlopt_auglag_measure(
      outer, constraint_tolerance,
    )
    best_value = state.value
    best_penalty = penalty
    best_feasible = feasible
    rho = if squared > 0.0 {
      (2.0 * state.value.abs() / squared).max(1.0e-6).min(10.0)
    } else {
      10.0
    }
  }
  let mut current = initial.to_owned()
  let mut previous_icm : Double? = None
  let mut iterations = 0
  let mut termination : NloptAuglagSlsqpTermination = IterationLimit
  while iterations < max_iterations {
    let remaining = max_evaluations - evaluations
    let local_budget = if remaining > 0 { remaining } else { 2147483647 }
    let local_result = @constrained.nlopt_ld_slsqp(
      x => {
        let state = evaluate(x)
        let mut value = state.value
        let gradient = state.gradient.copy()
        for i, h in state.constraints.equalities {
          let residual = h + lambda[i] / rho
          value += 0.5 * rho * residual * residual
          for j in 0..<gradient.length() {
            gradient[j] += rho *
              residual *
              state.constraints.equality_jacobian[i][j]
          }
        }
        if !pass_inequalities_to_local {
          for i, g in state.constraints.inequalities {
            let residual = -g + mu[i] / rho
            if residual > 0.0 {
              value += 0.5 * rho * residual * residual
              for j in 0..<gradient.length() {
                gradient[j] -= rho *
                  residual *
                  state.constraints.inequality_jacobian[i][j]
              }
            }
          }
        }
        if !value.is_finite() || gradient.any(v => !v.is_finite()) {
          raise OptimizeError::NumericalFailure("AUGLAG objective overflow")
        }
        {
          value,
          gradient,
          constraints: {
            equalities: [],
            equality_jacobian: [],
            inequalities: if pass_inequalities_to_local {
              state.constraints.inequalities
            } else {
              []
            },
            inequality_jacobian: if pass_inequalities_to_local {
              state.constraints.inequality_jacobian
            } else {
              []
            },
          },
        }
      },
      current,
      lo,
      hi,
      equality_count=0,
      inequality_count=local_inequalities,
      constraint_tolerance~,
      max_evaluations=local_budget,
      target_value?=if equality_count == 0 && penalized_inequalities == 0 {
        target_value
      } else {
        None
      },
      step_tolerance=local_step_tolerance,
      value_tolerance?=local_value_tolerance,
    )
    match local_result.termination {
      RoundoffLimited
      | Incompatible
      | SubproblemIterationLimit
      | IterationLimit => {
        termination = LocalFailure(local_result.termination)
        break
      }
      _ => ()
    }
    current = local_result.x
    let state = evaluate(current)
    let outer : ValueConstraints = {
      value: state.value,
      equalities: state.constraints.equalities,
      inequalities: if pass_inequalities_to_local {
        []
      } else {
        state.constraints.inequalities
      },
    }
    let (penalty, _, feasible) = nlopt_auglag_measure(
      outer, constraint_tolerance,
    )
    let mut icm = 0.0
    for i, h in state.constraints.equalities {
      icm = icm.max(h.abs())
      lambda[i] = (lambda[i] + rho * h).max(-1.0e20).min(1.0e20)
    }
    if !pass_inequalities_to_local {
      for i, g in state.constraints.inequalities {
        let violation = -g
        icm = icm.max(violation.max(-mu[i] / rho).abs())
        mu[i] = (mu[i] + rho * violation).max(0.0).min(1.0e20)
      }
    }
    if previous_icm is Some(previous) && icm > 0.5 * previous {
      rho *= 10.0
      if !rho.is_finite() {
        raise OptimizeError::NumericalFailure("AUGLAG penalty factor overflow")
      }
    }
    previous_icm = Some(icm)
    iterations += 1
    if (
        feasible &&
        (!best_feasible || penalty < best_penalty || state.value < best_value)
      ) ||
      (!best_feasible && penalty < best_penalty) {
      let reason : NloptAuglagSlsqpTermination? = if feasible &&
        target_value is Some(target) &&
        state.value < target {
        Some(StopValue)
      } else if feasible &&
        nlopt_stop_function(state.value, best_value, None, value_tolerance) {
        Some(FunctionTolerance)
      } else if feasible &&
        nlopt_stop_coordinates(current, best, axes, step_tolerance, None, None) {
        Some(ParameterTolerance)
      } else {
        None
      }
      best = current.copy()
      best_value = state.value
      best_penalty = penalty
      best_feasible = feasible
      if reason is Some(reason) {
        termination = reason
        break
      }
    }
    if evaluations >= max_evaluations {
      termination = EvaluationLimit
      break
    }
    if icm == 0.0 {
      termination = FunctionTolerance
      break
    }
  }
  {
    x: best,
    value: best_value,
    penalty: best_penalty,
    feasible: best_feasible,
    iterations,
    evaluations,
    termination,
  }
}
