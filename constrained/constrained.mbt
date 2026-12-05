///|
/// Values and row-oriented Jacobians for constraints `h(x)=0` and `g(x)>=0`.
#derive(Debug)
pub(all) struct Constraints {
  equalities : Array[Double]
  inequalities : Array[Double]
  equality_jacobian : Array[Array[Double]]
  inequality_jacobian : Array[Array[Double]]
}

///|
/// A checked objective, gradient, and constraints at the same point.
#derive(Debug)
pub(all) struct ConstrainedEvaluation {
  value : Double
  gradient : Array[Double]
  constraints : Constraints
}

///|
/// Nonlinear constrained result. Multipliers use `L = f - mu'h - lambda'g`.
#derive(Debug)
pub(all) struct ConstrainedSolution {
  solution : Solution
  equality_multipliers : Array[Double]
  inequality_multipliers : Array[Double]
  constraint_violation : Double
  complementarity : Double
}

///|
fn constrained_evaluate(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  x : ArrayView[Double],
  counts : (Int32, Int32)?,
) -> ConstrainedEvaluation raise {
  let state = objective(x)
  let c = state.constraints
  if !state.value.is_finite() ||
    state.gradient.length() != x.length() ||
    state.gradient.any(v => !v.is_finite()) ||
    c.equalities.any(v => !v.is_finite()) ||
    c.inequalities.any(v => !v.is_finite()) ||
    c.equality_jacobian.length() != c.equalities.length() ||
    c.inequality_jacobian.length() != c.inequalities.length() {
    raise OptimizeError::InvalidEvaluation(
      "invalid constrained callback values or dimensions",
    )
  }
  if counts is Some((eq, ineq)) &&
    (c.equalities.length() != eq || c.inequalities.length() != ineq) {
    raise OptimizeError::InvalidEvaluation(
      "constraint counts must remain constant",
    )
  }
  for row in c.equality_jacobian {
    if row.length() != x.length() || row.any(v => !v.is_finite()) {
      raise OptimizeError::InvalidEvaluation("invalid equality Jacobian")
    }
  }
  for row in c.inequality_jacobian {
    if row.length() != x.length() || row.any(v => !v.is_finite()) {
      raise OptimizeError::InvalidEvaluation("invalid inequality Jacobian")
    }
  }
  {
    value: state.value,
    gradient: state.gradient.copy(),
    constraints: {
      equalities: c.equalities.copy(),
      inequalities: c.inequalities.copy(),
      equality_jacobian: c.equality_jacobian.map(row => row.copy()),
      inequality_jacobian: c.inequality_jacobian.map(row => row.copy()),
    },
  }
}

///|
fn constrained_report(
  x : Array[Double],
  state : ConstrainedEvaluation,
  mu : Array[Double],
  lambda : Array[Double],
  iterations : Int32,
  evaluations : Int32,
  termination : Termination,
) -> ConstrainedSolution raise OptimizeError {
  let gradient = state.gradient.copy()
  let c = state.constraints
  let mut violation = 0.0
  let mut complementarity = 0.0
  for i in 0..<mu.length() {
    violation = violation.max(c.equalities[i].abs())
    for j in 0..<x.length() {
      gradient[j] -= mu[i] * c.equality_jacobian[i][j]
    }
  }
  for i in 0..<lambda.length() {
    violation = violation.max((-c.inequalities[i]).max(0.0))
    complementarity = complementarity.max((lambda[i] * c.inequalities[i]).abs())
    for j in 0..<x.length() {
      gradient[j] -= lambda[i] * c.inequality_jacobian[i][j]
    }
  }
  let norm = gradient_norm(gradient[:])
  if !norm.is_finite() || !violation.is_finite() || !complementarity.is_finite() {
    raise OptimizeError::NumericalFailure("constrained KKT residual overflow")
  }
  {
    solution: {
      x,
      value: state.value,
      gradient_norm: norm,
      iterations,
      evaluations,
      termination,
    },
    equality_multipliers: mu.copy(),
    inequality_multipliers: lambda.copy(),
    constraint_violation: violation,
    complementarity,
  }
}

///|
fn augmented_value(
  state : ConstrainedEvaluation,
  mu : ArrayView[Double],
  lambda : ArrayView[Double],
  penalty : Double,
) -> (Double, Array[Double]) raise OptimizeError {
  let c = state.constraints
  let gradient = state.gradient.copy()
  let mut value = state.value
  for i in 0..<mu.length() {
    let h = c.equalities[i]
    let weight = penalty * h - mu[i]
    value += -mu[i] * h + 0.5 * penalty * h * h
    for j in 0..<gradient.length() {
      gradient[j] += weight * c.equality_jacobian[i][j]
    }
  }
  for i in 0..<lambda.length() {
    let projected = (lambda[i] - penalty * c.inequalities[i]).max(0.0)
    value += 0.5 * ((projected - lambda[i]) / penalty) * (projected + lambda[i])
    for j in 0..<gradient.length() {
      gradient[j] -= projected * c.inequality_jacobian[i][j]
    }
  }
  if !value.is_finite() || gradient.any(v => !v.is_finite()) {
    raise OptimizeError::NumericalFailure("augmented objective overflow")
  }
  (value, gradient)
}

///|
/// Minimize a smooth objective with Powell-Hestenes-Rockafellar augmented
/// Lagrangian iterations and dense BFGS inner solves. The callback computes
/// objective, gradient, constraints and Jacobians together on every evaluation.
/// Equalities are zero and inequalities are nonnegative.
///
/// Infeasible starts are allowed. KKT termination requires stationarity,
/// feasibility and complementarity; it does not certify a global minimum.
/// Inner evaluations share the strict outer budget. On budget exhaustion the
/// returned point is the most recent completed outer checkpoint.
///
/// ```mbt check
/// test {
///   let result = @constrained.augmented_lagrangian(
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
///   assert_true(result.solution.termination is KktTolerance)
/// }
/// ```
pub fn augmented_lagrangian(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  feasibility_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 100,
  max_evaluations~ : Int32 = 10000,
  max_inner_iterations~ : Int32 = 1000,
  initial_penalty~ : Double = 2.0,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> ConstrainedSolution raise {
  if initial.is_empty() ||
    initial.any(v => !v.is_finite()) ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    !feasibility_tolerance.is_finite() ||
    feasibility_tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    max_inner_iterations < 1 ||
    !initial_penalty.is_finite() ||
    initial_penalty <= 0.0 {
    raise OptimizeError::InvalidInput(
      "invalid augmented Lagrangian options or initial point",
    )
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let mut x = initial.to_owned()
  let mut state = constrained_evaluate(objective, x[:], None)
  let counts = (
    state.constraints.equalities.length(),
    state.constraints.inequalities.length(),
  )
  let mu = Array::make(counts.0, 0.0)
  let lambda = Array::make(counts.1, 0.0)
  let mut penalty = initial_penalty
  let mut previous_residual = 0.0
  let evaluations = Ref(1)
  let mut previous : (Array[Double], Double)? = None
  for iteration in 0..<=max_iterations {
    let current = constrained_report(
      x,
      state,
      mu,
      lambda,
      iteration,
      evaluations.val,
      MaxIterations,
    )
    if current.solution.gradient_norm <= gradient_tolerance &&
      current.constraint_violation <= feasibility_tolerance &&
      current.complementarity <= feasibility_tolerance {
      return constrained_report(
        x,
        state,
        mu,
        lambda,
        iteration,
        evaluations.val,
        KktTolerance,
      )
    }
    if iteration == max_iterations {
      return current
    }
    if evaluations.val >= max_evaluations {
      return constrained_report(
        x,
        state,
        mu,
        lambda,
        iteration,
        evaluations.val,
        MaxEvaluations,
      )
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
      return constrained_report(
        x,
        state,
        mu,
        lambda,
        iteration,
        evaluations.val,
        reason,
      )
    }
    if step_tolerance is Some(_) || value_tolerance is Some(_) {
      previous = Some((x.copy(), state.value))
    }
    let inner = minimize(
      point => {
        let next = constrained_evaluate(objective, point, Some(counts))
        evaluations.val += 1
        augmented_value(next, mu[:], lambda[:], penalty)
      },
      x[:],
      algorithm=Bfgs,
      gradient_tolerance=(0.1 * gradient_tolerance).max(1.0e-12),
      max_iterations=max_inner_iterations,
      max_evaluations=max_evaluations - evaluations.val,
    )
    if inner.termination is MaxEvaluations || evaluations.val >= max_evaluations {
      return constrained_report(
        x,
        state,
        mu,
        lambda,
        iteration,
        evaluations.val,
        MaxEvaluations,
      )
    }
    if !(inner.termination is GradientTolerance) {
      raise OptimizeError::NumericalFailure(
        "augmented Lagrangian inner solve did not converge",
      )
    }
    x = inner.x
    state = constrained_evaluate(objective, x[:], Some(counts))
    evaluations.val += 1
    for i in 0..<mu.length() {
      mu[i] -= penalty * state.constraints.equalities[i]
    }
    for i in 0..<lambda.length() {
      lambda[i] = (lambda[i] - penalty * state.constraints.inequalities[i]).max(
        0.0,
      )
    }
    if mu.any(v => !v.is_finite()) || lambda.any(v => !v.is_finite()) {
      raise OptimizeError::NumericalFailure("constrained multiplier overflow")
    }
    let next = constrained_report(
      x,
      state,
      mu,
      lambda,
      iteration + 1,
      evaluations.val,
      MaxIterations,
    )
    let residual = next.constraint_violation.max(next.complementarity)
    if iteration >= 2 && residual > 0.8 * previous_residual {
      penalty *= 2.0
      if !penalty.is_finite() {
        raise OptimizeError::NumericalFailure(
          "augmented Lagrangian penalty overflow",
        )
      }
    }
    previous_residual = residual
  }
  abort("unreachable")
}
