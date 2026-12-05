///|
/// A successful feasibility-restoration attempt.
#derive(Debug)
pub(all) struct RestorationEvent {
  iteration : Int32
  initial_violation : Double
  final_violation : Double
  iterations : Int32
}

///|
fn constraint_l1(c : Constraints) -> Double raise OptimizeError {
  let mut result = 0.0
  for h in c.equalities {
    result += h.abs()
  }
  for g in c.inequalities {
    result += (-g).max(0.0)
  }
  if !result.is_finite() {
    raise OptimizeError::NumericalFailure("constraint merit overflow")
  }
  result
}

///|
fn feasibility_model(c : Constraints) -> (Array[Double], Array[Array[Double]]) {
  let residual = c.equalities.copy()
  let jacobian = c.equality_jacobian.map(row => row.copy())
  for i in 0..<c.inequalities.length() {
    if c.inequalities[i] < 0.0 {
      residual.push(c.inequalities[i])
      jacobian.push(c.inequality_jacobian[i].copy())
    }
  }
  (residual, jacobian)
}

///|
fn feasibility_merit(c : Constraints) -> Double raise OptimizeError {
  let (residual, _) = feasibility_model(c)
  let norm = gradient_norm(residual[:])
  let value = 0.5 * norm * norm
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("restoration merit overflow")
  }
  value
}

///|
fn restore_feasibility(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  initial_state : ConstrainedEvaluation,
  counts : (Int32, Int32),
  evaluations : Ref[Int32],
  max_evaluations : Int32,
  subproblem_evaluations : Ref[Int32],
  max_subproblem_evaluations : Int32,
  max_iterations : Int32,
  feasibility_tolerance : Double,
  damping : Double,
  reduction : Double,
) -> (Array[Double], ConstrainedEvaluation, Int32)? raise {
  let target = (1.0 - reduction) * feasibility_merit(initial_state.constraints)
  let mut x = initial.to_owned()
  let mut state = initial_state
  for iteration in 0..<max_iterations {
    if subproblem_evaluations.val >= max_subproblem_evaluations {
      raise OptimizeError::NumericalFailure(
        "SQP subproblem evaluation budget exceeded",
      )
    }
    subproblem_evaluations.val += 1
    let (residual, jacobian) = feasibility_model(state.constraints)
    let n = x.length()
    let rows = jacobian.map(row => row.copy())
    let rhs = residual.map(value => -value)
    for i in 0..<n {
      rows.push([ for j in 0..<n => if i == j { damping.sqrt() } else { 0.0 } ])
      rhs.push(0.0)
    }
    let direction = @linalg.least_squares(rows[:], rhs[:]) catch {
      error =>
        raise OptimizeError::NumericalFailure(
          "restoration solve failed: \{Repr(error)}",
        )
    }
    let mut slope = 0.0
    for i in 0..<residual.length() {
      slope += residual[i] * dot(jacobian[i][:], direction[:])
    }
    let merit = feasibility_merit(state.constraints)
    if !slope.is_finite() || slope >= 0.0 {
      raise OptimizeError::NumericalFailure(
        "restoration has no finite descent direction",
      )
    }
    let mut alpha = 1.0
    let mut accepted : (Array[Double], ConstrainedEvaluation)? = None
    for _ in 0..<64 {
      if evaluations.val >= max_evaluations {
        return None
      }
      let candidate = x.mapi((i, value) => value + alpha * direction[i])
      if candidate.any(value => !value.is_finite()) || candidate == x {
        raise OptimizeError::NumericalFailure(
          "restoration trial is not representable",
        )
      }
      let trial = constrained_evaluate(objective, candidate[:], Some(counts))
      evaluations.val += 1
      if feasibility_merit(trial.constraints) <= merit + 1.0e-4 * alpha * slope {
        accepted = Some((candidate, trial))
        break
      }
      alpha *= 0.5
    }
    guard accepted is Some((next_x, next_state)) else {
      raise OptimizeError::LineSearchFailed
    }
    x = next_x
    state = next_state
    let report = constrained_report(
      x,
      state,
      Array::make(counts.0, 0.0),
      Array::make(counts.1, 0.0),
      0,
      evaluations.val,
      MaxIterations,
    )
    if feasibility_merit(state.constraints) <= target ||
      report.constraint_violation <= feasibility_tolerance {
      return Some((x, state, iteration + 1))
    }
  }
  raise OptimizeError::NumericalFailure("restoration iteration limit reached")
}
