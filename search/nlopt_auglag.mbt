// Adapted from NLopt 2.11.0 src/algs/auglag/auglag.c.
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
/// Available NLopt-derived subsidiary solvers for augmented Lagrangian search.
#derive(Debug, Eq)
pub(all) enum NloptAuglagLocal {
  NelderMead
  Subplex
  Cobyla
}

///|
/// Why an NLopt-derived augmented Lagrangian search stopped.
#derive(Debug, Eq)
pub(all) enum NloptAuglagTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  IterationLimit
  EvaluationLimit
}

///|
/// Best point selected by an NLopt-derived augmented Lagrangian search.
/// `penalty` is the sum of absolute equality and positive inequality
/// violations before applying the constraint tolerance.
#derive(Debug)
pub(all) struct NloptAuglagSolution {
  x : Array[Double]
  value : Double
  penalty : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : NloptAuglagTermination
}

///|
fn nlopt_auglag_measure(
  state : ValueConstraints,
  tolerance : Double,
) -> (Double, Double, Bool) raise OptimizeError {
  let mut penalty = 0.0
  let mut squared = 0.0
  let mut feasible = true
  for h in state.equalities {
    penalty += h.abs()
    squared += h * h
    feasible = feasible && h.abs() <= tolerance
  }
  for g in state.inequalities {
    let violation = (-g).max(0.0)
    penalty += violation
    squared += violation * violation
    feasible = feasible && g >= -tolerance
  }
  if !penalty.is_finite() || !squared.is_finite() {
    raise OptimizeError::NumericalFailure("AUGLAG constraint penalty overflow")
  }
  (penalty, squared, feasible)
}

///|
/// NLopt 2.11.0-derived `NLOPT_AUGLAG`, `NLOPT_LN_AUGLAG` and
/// `NLOPT_LD_AUGLAG` using a Nelder-Mead, Subplex or COBYLA subsidiary solver.
/// The `LD` default is gradient-based in NLopt, but this API defaults to
/// Nelder-Mead and does not support gradient local solvers. The combined callback follows
/// nlopt4m's `g(x) >= 0` convention; declared constraint counts are checked
/// on every call. Only finite boxes, a common constraint tolerance and these
/// three local solvers are currently supported. The local coordinate tolerance
/// must have a positive absolute or relative component.
///
/// The outer objective is evaluated after every local search even if the
/// evaluation limit has just been reached. If the limit is already reached
/// by the initial constrained evaluation, NLopt runs the first local search
/// without that limit; evaluation counts can substantially exceed the budget.
/// `max_iterations` is an additional nlopt4m limit. Time limits, cancellation,
/// gradients and arbitrary subsidiary solvers are not supported. COBYLA
/// roundoff or iteration-limit failures raise a numerical error.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_auglag(
///     x => { value: x[0] * x[0], equalities: [x[0] - 0.5], inequalities: [], },
///     [0.8],
///     [-1.0],
///     [1.0],
///     equality_count=1,
///     inequality_count=0,
///     local_solver=Cobyla,
///     local_step_tolerance={ absolute: 0.0, relative: 0.05, },
///     max_evaluations=100,
///   )
///   assert_true(result.penalty < 0.01)
/// }
/// ```
#alias(nlopt_ln_auglag)
#alias(nlopt_ld_auglag)
pub fn nlopt_auglag(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  equality_count~ : Int32,
  inequality_count~ : Int32,
  local_step_tolerance~ : @common.Tolerance,
  local_solver~ : NloptAuglagLocal = NelderMead,
  constraint_tolerance~ : Double = 0.0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  local_value_tolerance? : @common.Tolerance,
) -> NloptAuglagSolution raise {
  nlopt_auglag_impl(
    objective,
    initial,
    lower,
    upper,
    equality_count~,
    inequality_count~,
    local_step_tolerance~,
    local_solver~,
    constraint_tolerance~,
    max_iterations~,
    max_evaluations~,
    target_value?,
    step_tolerance?,
    value_tolerance?,
    local_value_tolerance?,
    pass_inequalities=false,
  )
}

///|
fn nlopt_auglag_impl(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  equality_count~ : Int32,
  inequality_count~ : Int32,
  local_step_tolerance~ : @common.Tolerance,
  local_solver~ : NloptAuglagLocal,
  constraint_tolerance~ : Double,
  max_iterations~ : Int32,
  max_evaluations~ : Int32,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  local_value_tolerance? : @common.Tolerance,
  pass_inequalities~ : Bool,
) -> NloptAuglagSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  if max_iterations == 0 || equality_count < 0 || inequality_count < 0 {
    raise OptimizeError::InvalidInput(
      "invalid AUGLAG iteration or constraint count",
    )
  }
  if !constraint_tolerance.is_finite() || constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid AUGLAG constraint tolerance")
  }
  @support.validate_tolerance(Some(local_step_tolerance))
  if local_step_tolerance.absolute == 0.0 &&
    local_step_tolerance.relative == 0.0 {
    raise OptimizeError::InvalidInput(
      "AUGLAG local step tolerance must be positive",
    )
  }
  @support.validate_tolerance(local_value_tolerance)
  nlopt_validate_tolerances(
    initial.length(),
    step_tolerance,
    value_tolerance,
    None,
    None,
    "AUGLAG",
  )
  let (lo, hi, _) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<initial.length() => i ]
  let counts = Some((equality_count, inequality_count))
  let multipliers = Array::make(equality_count, 0.0)
  let penalized_count = if pass_inequalities { 0 } else { inequality_count }
  let inequality_multipliers = Array::make(penalized_count, 0.0)
  let mut evaluations = 0
  let mut best = initial.to_owned()
  let mut best_value = 0.0
  let mut best_penalty = 0.0
  let mut best_feasible = false
  let mut found = false
  let mut rho = 1.0
  if equality_count > 0 || penalized_count > 0 {
    let (state, _) = checked_value_constraints(
      objective, initial, constraint_tolerance, counts,
    )
    evaluations += 1
    let outer : ValueConstraints = {
      value: state.value,
      equalities: state.equalities,
      inequalities: if pass_inequalities {
        []
      } else {
        state.inequalities
      },
    }
    let (penalty, squared, feasible) = nlopt_auglag_measure(
      outer, constraint_tolerance,
    )
    best_value = state.value
    best_penalty = penalty
    best_feasible = feasible
    found = true
    rho = if squared > 0.0 {
      (2.0 * state.value.abs() / squared).max(1.0e-6).min(10.0)
    } else {
      10.0
    }
  }
  let mut current = initial.to_owned()
  let mut previous_icm : Double? = None
  let mut iterations = 0
  let mut termination : NloptAuglagTermination = IterationLimit
  while iterations < max_iterations {
    let steps = nlopt_mlsl_steps(current[:], lo[:], hi[:])
    let remaining = max_evaluations - evaluations
    let local_budget = if remaining > 0 { remaining } else { 2147483647 }
    let local_target = if equality_count == 0 && penalized_count == 0 {
      target_value
    } else {
      None
    }
    let local_evaluate : (ArrayView[Double]) -> ValueConstraints raise = x => {
      if evaluations == 2147483647 {
        raise OptimizeError::NumericalFailure(
          "AUGLAG evaluation count overflow",
        )
      }
      let (state, _) = checked_value_constraints(
        objective, x, constraint_tolerance, counts,
      )
      evaluations += 1
      let mut value = state.value
      for i, h in state.equalities {
        let residual = h + multipliers[i] / rho
        value += 0.5 * rho * residual * residual
      }
      if !pass_inequalities {
        for i, g in state.inequalities {
          let residual = -g + inequality_multipliers[i] / rho
          if residual > 0.0 {
            value += 0.5 * rho * residual * residual
          }
        }
      }
      if !value.is_finite() {
        raise OptimizeError::NumericalFailure("AUGLAG objective overflow")
      }
      {
        value,
        equalities: [],
        inequalities: if pass_inequalities {
          state.inequalities
        } else {
          []
        },
      }
    }
    let local_objective : (ArrayView[Double]) -> Double raise = x => {
      local_evaluate(x).value
    }
    current = match local_solver {
      NelderMead => {
        let result = nlopt_nelder_mead(
          local_objective,
          current[:],
          lo[:],
          hi[:],
          steps[:],
          max_iterations=2147483647,
          max_evaluations=local_budget,
          target_value?=local_target,
          step_tolerance=local_step_tolerance,
          value_tolerance?=local_value_tolerance,
        )
        result.x
      }
      Subplex => {
        let result = nlopt_subplex(
          local_objective,
          current[:],
          lo[:],
          hi[:],
          steps[:],
          max_iterations=2147483647,
          max_evaluations=local_budget,
          target_value?=local_target,
          step_tolerance=local_step_tolerance,
          value_tolerance?=local_value_tolerance,
        )
        result.x
      }
      Cobyla => {
        let result = nlopt_ln_cobyla(
          local_evaluate,
          current[:],
          lo[:],
          hi[:],
          steps[:],
          equality_count=0,
          inequality_count=if pass_inequalities { inequality_count } else { 0 },
          constraint_tolerance~,
          max_iterations=2147483647,
          max_evaluations=local_budget,
          target_value?=local_target,
          step_tolerance=local_step_tolerance,
          value_tolerance?=local_value_tolerance,
        )
        match result.termination {
          Roundoff | IterationLimit =>
            raise OptimizeError::NumericalFailure(
              "AUGLAG COBYLA local search failed",
            )
          _ => ()
        }
        result.x
      }
    }
    if evaluations == 2147483647 {
      raise OptimizeError::NumericalFailure("AUGLAG evaluation count overflow")
    }
    let (state, _) = checked_value_constraints(
      objective,
      current[:],
      constraint_tolerance,
      counts,
    )
    evaluations += 1
    let outer : ValueConstraints = {
      value: state.value,
      equalities: state.equalities,
      inequalities: if pass_inequalities {
        []
      } else {
        state.inequalities
      },
    }
    let (penalty, _, feasible) = nlopt_auglag_measure(
      outer, constraint_tolerance,
    )
    let mut icm = 0.0
    for i, h in state.equalities {
      icm = icm.max(h.abs())
      multipliers[i] = (multipliers[i] + rho * h).max(-1.0e20).min(1.0e20)
    }
    if !pass_inequalities {
      for i, g in state.inequalities {
        let violation = -g
        icm = icm.max(violation.max(-inequality_multipliers[i] / rho).abs())
        inequality_multipliers[i] = (inequality_multipliers[i] + rho * violation)
          .max(0.0)
          .min(1.0e20)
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
    if !found ||
      (
        feasible &&
        (!best_feasible || penalty < best_penalty || state.value < best_value)
      ) ||
      (!best_feasible && penalty < best_penalty) {
      let reason : NloptAuglagTermination? = if feasible &&
        target_value is Some(target) &&
        state.value < target {
        Some(StopValue)
      } else if feasible &&
        found &&
        nlopt_stop_function(state.value, best_value, None, value_tolerance) {
        Some(FunctionTolerance)
      } else if feasible &&
        found &&
        nlopt_stop_coordinates(
          current[:],
          best[:],
          axes[:],
          step_tolerance,
          None,
          None,
        ) {
        Some(ParameterTolerance)
      } else {
        None
      }
      best = current.copy()
      best_value = state.value
      best_penalty = penalty
      best_feasible = feasible
      found = true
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
