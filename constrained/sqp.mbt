///|
/// SQP result and successful restoration attempts.
#derive(Debug)
pub(all) struct SqpSolution {
  constrained : ConstrainedSolution
  restoration : Array[RestorationEvent]
  subproblem_evaluations : Int32
}

///|
fn lagrangian_gradient(
  state : ConstrainedEvaluation,
  mu : ArrayView[Double],
  lambda : ArrayView[Double],
) -> Array[Double] {
  let gradient = state.gradient.copy()
  for i in 0..<mu.length() {
    for j in 0..<gradient.length() {
      gradient[j] -= mu[i] * state.constraints.equality_jacobian[i][j]
    }
  }
  for i in 0..<lambda.length() {
    for j in 0..<gradient.length() {
      gradient[j] -= lambda[i] * state.constraints.inequality_jacobian[i][j]
    }
  }
  gradient
}

///|
fn sqp_bfgs(
  matrix : Array[Array[Double]],
  step : ArrayView[Double],
  old_state : ConstrainedEvaluation,
  new_state : ConstrainedEvaluation,
  mu : ArrayView[Double],
  lambda : ArrayView[Double],
) -> Unit raise OptimizeError {
  let before = lagrangian_gradient(old_state, mu, lambda)
  let after = lagrangian_gradient(new_state, mu, lambda)
  let y = after.mapi((i, value) => value - before[i])
  let bs = matrix_vector(matrix, step)
  let sbs = dot(step, bs[:])
  let sy = dot(step, y[:])
  if !sbs.is_finite() || !sy.is_finite() {
    raise OptimizeError::NumericalFailure("SQP Hessian update overflow")
  }
  if sbs <= 0.0 {
    return
  }
  let theta = if sy >= 0.2 * sbs { 1.0 } else { 0.8 * sbs / (sbs - sy) }
  let z = y.mapi((i, value) => theta * value + (1.0 - theta) * bs[i])
  let sz = dot(step, z[:])
  if !sz.is_finite() || sz <= 0.0 {
    raise OptimizeError::NumericalFailure(
      "SQP Hessian update lost positive curvature",
    )
  }
  for i in 0..<step.length() {
    for j in 0..<step.length() {
      matrix[i][j] += z[i] * z[j] / sz - bs[i] * bs[j] / sbs
      if !matrix[i][j].is_finite() {
        raise OptimizeError::NumericalFailure("SQP Hessian update overflow")
      }
    }
  }
}

///|
/// Sequential quadratic programming with damped BFGS and feasibility
/// restoration when the linearized constraints are inconsistent.
/// Constraints use `h(x)=0`, `g(x)>=0`, and multipliers use
/// `L = f - mu'h - lambda'g`. Callback evaluations, including restoration
/// and rejected line-search trials, share the strict objective budget.
/// Quadratic and restoration models share a synthetic evaluation budget,
/// separate from the objective budget.
///
/// ```mbt check
/// test {
///   let result = @constrained.sqp_with_restoration(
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
///   )
///   assert_true(result.constrained.solution.termination is KktTolerance)
/// }
/// ```
pub fn sqp_with_restoration(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  feasibility_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 100,
  max_evaluations~ : Int32 = 10000,
  max_subproblem_iterations~ : Int32 = 1000,
  max_subproblem_evaluations~ : Int32 = 10000,
  max_restoration_iterations~ : Int32 = 100,
  restoration_damping~ : Double = 1.0e-3,
  restoration_reduction~ : Double = 0.1,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> SqpSolution raise {
  if initial.is_empty() ||
    initial.any(value => !value.is_finite()) ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    !feasibility_tolerance.is_finite() ||
    feasibility_tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    max_subproblem_iterations < 1 ||
    max_subproblem_evaluations < 1 ||
    max_restoration_iterations < 1 ||
    !restoration_damping.is_finite() ||
    restoration_damping <= 0.0 ||
    !restoration_reduction.is_finite() ||
    restoration_reduction <= 0.0 ||
    restoration_reduction >= 1.0 {
    raise OptimizeError::InvalidInput("invalid SQP options or initial point")
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let mut x = initial.to_owned()
  let mut state = constrained_evaluate(objective, x[:], None)
  let counts = (
    state.constraints.equalities.length(),
    state.constraints.inequalities.length(),
  )
  let mut mu = Array::make(counts.0, 0.0)
  let mut lambda = Array::make(counts.1, 0.0)
  let mut matrix = identity_matrix(x.length())
  let mut penalty = 1.0
  let evaluations = Ref(1)
  let subproblem_evaluations = Ref(0)
  let events : Array[RestorationEvent] = []
  let mut previous : (Array[Double], Double)? = None
  for iteration in 0..<=max_iterations {
    let report = constrained_report(
      x,
      state,
      mu,
      lambda,
      iteration,
      evaluations.val,
      MaxIterations,
    )
    if report.solution.gradient_norm <= gradient_tolerance &&
      report.constraint_violation <= feasibility_tolerance &&
      report.complementarity <= feasibility_tolerance {
      return {
        constrained: constrained_report(
          x,
          state,
          mu,
          lambda,
          iteration,
          evaluations.val,
          KktTolerance,
        ),
        restoration: events,
        subproblem_evaluations: subproblem_evaluations.val,
      }
    }
    if iteration == max_iterations {
      return {
        constrained: report,
        restoration: events,
        subproblem_evaluations: subproblem_evaluations.val,
      }
    }
    if evaluations.val >= max_evaluations {
      return {
        constrained: constrained_report(
          x,
          state,
          mu,
          lambda,
          iteration,
          evaluations.val,
          MaxEvaluations,
        ),
        restoration: events,
        subproblem_evaluations: subproblem_evaluations.val,
      }
    }
    if previous is Some((old_x, old_value)) &&
      stagnation_reason(
        old_x[:],
        old_value,
        x[:],
        state.value,
        step_tolerance,
        value_tolerance,
      )
      is Some(reason) {
      return {
        constrained: constrained_report(
          x,
          state,
          mu,
          lambda,
          iteration,
          evaluations.val,
          reason,
        ),
        restoration: events,
        subproblem_evaluations: subproblem_evaluations.val,
      }
    }
    if step_tolerance is Some(_) || value_tolerance is Some(_) {
      previous = Some((x.copy(), state.value))
    }
    let remaining = max_subproblem_evaluations - subproblem_evaluations.val
    if remaining <= 0 {
      raise OptimizeError::NumericalFailure(
        "SQP subproblem evaluation budget exceeded",
      )
    }
    let qp_evaluations = Ref(1)
    let qp = Some(
      quadratic_minimize_inner(
        matrix[:],
        state.gradient[:],
        state.constraints.equality_jacobian[:],
        state.constraints.equalities.map(v => -v)[:],
        state.constraints.inequality_jacobian[:],
        state.constraints.inequalities.map(v => -v)[:],
        Array::make(x.length(), 0.0),
        qp_evaluations,
        tolerance=(0.01 * gradient_tolerance).min(1.0e-8).max(1.0e-12),
        max_iterations=max_subproblem_iterations,
        max_evaluations=remaining,
      ),
    ) catch {
      QpInfeasible::_ => None
      error => raise error
    }
    subproblem_evaluations.val += qp_evaluations.val
    if qp is None {
      let restored = restore_feasibility(
        objective,
        x[:],
        state,
        counts,
        evaluations,
        max_evaluations,
        subproblem_evaluations,
        max_subproblem_evaluations,
        max_restoration_iterations,
        feasibility_tolerance,
        restoration_damping,
        restoration_reduction,
      )
      guard restored is Some((restored_x, restored_state, steps)) else {
        return {
          constrained: constrained_report(
            x,
            state,
            mu,
            lambda,
            iteration,
            evaluations.val,
            MaxEvaluations,
          ),
          restoration: events,
          subproblem_evaluations: subproblem_evaluations.val,
        }
      }
      let next = constrained_report(
        restored_x,
        restored_state,
        Array::make(counts.0, 0.0),
        Array::make(counts.1, 0.0),
        iteration + 1,
        evaluations.val,
        MaxIterations,
      )
      events.push({
        iteration,
        initial_violation: report.constraint_violation,
        final_violation: next.constraint_violation,
        iterations: steps,
      })
      x = restored_x
      state = restored_state
      matrix = identity_matrix(x.length())
      mu = Array::make(counts.0, 0.0)
      lambda = Array::make(counts.1, 0.0)
      continue
    }
    guard qp is Some(q) else { abort("unreachable") }
    if !(q.solution.termination is KktTolerance) {
      raise OptimizeError::NumericalFailure(
        "SQP quadratic subproblem did not converge",
      )
    }
    let qp_report = constrained_report(
      x,
      state,
      q.equality_multipliers,
      q.inequality_multipliers,
      iteration,
      evaluations.val,
      MaxIterations,
    )
    if qp_report.solution.gradient_norm <= gradient_tolerance &&
      qp_report.constraint_violation <= feasibility_tolerance &&
      qp_report.complementarity <= feasibility_tolerance {
      return {
        constrained: constrained_report(
          x,
          state,
          q.equality_multipliers,
          q.inequality_multipliers,
          iteration,
          evaluations.val,
          KktTolerance,
        ),
        restoration: events,
        subproblem_evaluations: subproblem_evaluations.val,
      }
    }
    for v in q.equality_multipliers {
      penalty = penalty.max(v.abs() + 1.0)
    }
    for v in q.inequality_multipliers {
      penalty = penalty.max(v.abs() + 1.0)
    }
    let violation = constraint_l1(state.constraints)
    let merit = state.value + penalty * violation
    let slope = dot(state.gradient[:], q.solution.x[:]) - penalty * violation
    if !penalty.is_finite() ||
      !merit.is_finite() ||
      !slope.is_finite() ||
      slope >= 0.0 {
      raise OptimizeError::NumericalFailure(
        "SQP merit has no finite descent direction",
      )
    }
    let mut alpha = 1.0
    let mut accepted : (Array[Double], ConstrainedEvaluation)? = None
    for _ in 0..<64 {
      if evaluations.val >= max_evaluations {
        return {
          constrained: constrained_report(
            x,
            state,
            mu,
            lambda,
            iteration,
            evaluations.val,
            MaxEvaluations,
          ),
          restoration: events,
          subproblem_evaluations: subproblem_evaluations.val,
        }
      }
      let trial_x = x.mapi((i, value) => value + alpha * q.solution.x[i])
      if trial_x.any(v => !v.is_finite()) || trial_x == x {
        raise OptimizeError::NumericalFailure("SQP trial is not representable")
      }
      let trial = constrained_evaluate(objective, trial_x[:], Some(counts))
      evaluations.val += 1
      let trial_merit = trial.value + penalty * constraint_l1(trial.constraints)
      if !trial_merit.is_finite() {
        raise OptimizeError::NumericalFailure("SQP merit overflow")
      }
      if trial_merit <= merit + 1.0e-4 * alpha * slope {
        accepted = Some((trial_x, trial))
        break
      }
      alpha *= 0.5
    }
    guard accepted is Some((next_x, next_state)) else {
      raise OptimizeError::LineSearchFailed
    }
    mu = mu.mapi((i, v) => (1.0 - alpha) * v + alpha * q.equality_multipliers[i])
    lambda = lambda.mapi((i, v) => {
      (1.0 - alpha) * v + alpha * q.inequality_multipliers[i]
    })
    let step = next_x.mapi((i, v) => v - x[i])
    sqp_bfgs(matrix, step[:], state, next_state, mu[:], lambda[:])
    x = next_x
    state = next_state
  }
  abort("unreachable")
}
