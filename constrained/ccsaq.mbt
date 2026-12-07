///|
/// Result of a bounded conservative quadratic approximation search.
/// `constraint_violation` is the maximum raw inequality violation.
#derive(Debug)
pub(all) struct CcsaqSolution {
  x : Array[Double]
  value : Double
  constraint_violation : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : Termination
}

///|
priv struct CcsaqPoint {
  x : Array[Double]
  state : ConstrainedEvaluation
  violation : Double
}

///|
fn ccsaq_violation(state : ConstrainedEvaluation) -> Double {
  let mut result = 0.0
  for value in state.constraints.inequalities {
    result = result.max((-value).max(0.0))
  }
  result
}

///|
fn ccsaq_better(a : CcsaqPoint, b : CcsaqPoint, tolerance : Double) -> Bool {
  if a.violation <= tolerance {
    b.violation > tolerance || a.state.value < b.state.value
  } else {
    b.violation > tolerance &&
    (
      a.violation < b.violation ||
      (a.violation == b.violation && a.state.value < b.state.value)
    )
  }
}

///|
fn ccsaq_result(
  best : CcsaqPoint,
  tolerance : Double,
  iterations : Int32,
  evaluations : Int32,
  termination : Termination,
) -> CcsaqSolution {
  {
    x: best.x.copy(),
    value: best.state.value,
    constraint_violation: best.violation,
    feasible: best.violation <= tolerance,
    iterations,
    evaluations,
    termination,
  }
}

///|
fn ccsaq_merit(
  point : CcsaqPoint,
  scales : ArrayView[Double],
  tolerance : Double,
  penalty : Double,
) -> Double raise OptimizeError {
  let mut residual = 0.0
  for i, value in point.state.constraints.inequalities {
    residual += (-value / scales[i] - tolerance / scales[i]).max(0.0)
  }
  let merit = point.state.value + penalty * residual
  if !merit.is_finite() {
    raise OptimizeError::NumericalFailure("CCSA merit overflow")
  }
  merit
}

///|
/// Conservative convex separable quadratic approximations for a finite box
/// and nonlinear inequalities `g(x)>=0`. Equalities are not supported.
/// Objective and inequality gradients are required on every callback.
///
/// The convex subproblem uses a bounded dual and an L1 penalty for model
/// infeasibility. Models are checked for conservativeness at each trial; a
/// failed check increases their curvature and retries. This independent
/// variant does not reproduce NLopt CCSAQ's dual solver, stopping rules or
/// update policy, and does not claim NLopt equivalence.
///
/// The best feasible evaluated point is returned, or the least-violating one
/// if none is feasible. Evaluations include rejected trials. Step stagnation
/// is not a stationarity certificate. Callback and numerical errors propagate.
///
/// ```mbt check
/// test {
///   let result = @constrained.ccsaq(
///     x => {
///       value: x[0] * x[0],
///       gradient: [2.0 * x[0]],
///       constraints: {
///         equalities: [],
///         inequalities: [x[0] - 0.5],
///         equality_jacobian: [],
///         inequality_jacobian: [[1.0]],
///       },
///     },
///     [0.8],
///     [0.0],
///     [1.0],
///   )
///   assert_true(result.feasible)
///   assert_true(result.value < 0.26)
/// }
/// ```
pub fn ccsaq(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step~ : Double = 0.25,
  step_tolerance~ : Double = 1.0e-8,
  feasibility_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  max_inner_iterations~ : Int32 = 40,
  max_dual_sweeps~ : Int32 = 100,
) -> CcsaqSolution raise {
  ccsa_search(
    objective, initial, lower, upper, false, initial_step, step_tolerance, feasibility_tolerance,
    max_iterations, max_evaluations, max_inner_iterations, max_dual_sweeps,
  )
}

///|
fn ccsa_search(
  objective : (ArrayView[Double]) -> ConstrainedEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  moving_asymptotes : Bool,
  initial_step : Double,
  step_tolerance : Double,
  feasibility_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  max_inner_iterations : Int32,
  max_dual_sweeps : Int32,
) -> CcsaqSolution raise {
  if !initial_step.is_finite() ||
    initial_step <= 0.0 ||
    initial_step > 1.0 ||
    !step_tolerance.is_finite() ||
    step_tolerance <= 0.0 ||
    !feasibility_tolerance.is_finite() ||
    feasibility_tolerance < 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    max_inner_iterations < 1 ||
    max_dual_sweeps < 1 {
    raise OptimizeError::InvalidInput("invalid CCSA options")
  }
  let (lo, hi, widths) = @bounds.validate_box(initial, lower, upper)
  let start = initial.to_owned()
  let state = constrained_evaluate(objective, start[:], None)
  if !state.constraints.equalities.is_empty() {
    raise OptimizeError::InvalidInput("CCSA methods do not support equalities")
  }
  let count = state.constraints.inequalities.length()
  let first : CcsaqPoint = {
    x: start,
    state,
    violation: ccsaq_violation(state),
  }
  let mut best = first
  let mut current = first
  let mut evaluations = 1
  let mut curvature = 1.0
  let asymptotes = Array::make(widths.length(), 2.0 * initial_step)
  let previous_step = Array::make(widths.length(), 0.0)
  for iteration in 0..<max_iterations {
    if evaluations >= max_evaluations {
      return ccsaq_result(
        best,
        feasibility_tolerance,
        iteration,
        evaluations,
        MaxEvaluations,
      )
    }
    if widths.all(width => width == 0.0) {
      return ccsaq_result(
        best,
        feasibility_tolerance,
        iteration,
        evaluations,
        StepStagnation,
      )
    }
    let gradient = current.state.gradient.mapi((i, value) => value * widths[i])
    let raw_rows = current.state.constraints.inequality_jacobian.map(row => {
      row.mapi((i, value) => -value * widths[i])
    })
    if gradient.any(value => !value.is_finite()) ||
      raw_rows.any(row => row.any(value => !value.is_finite())) {
      raise OptimizeError::NumericalFailure("CCSA scaled gradient overflow")
    }
    let scales = raw_rows.mapi((i, row) => {
      let mut scale = current.state.constraints.inequalities[i]
        .abs()
        .max(feasibility_tolerance)
      for value in row {
        scale = scale.max(value.abs())
      }
      if scale == 0.0 {
        1.0
      } else {
        scale
      }
    })
    let rows = raw_rows.mapi((i, row) => row.map(value => value / scales[i]))
    let constants = current.state.constraints.inequalities.mapi((i, value) => {
      -value / scales[i] - feasibility_tolerance / scales[i]
    })
    let positions = widths.mapi((i, width) => {
      if width == 0.0 {
        0.0
      } else {
        (current.x[i] - lo[i]) / width
      }
    })
    let low = positions.mapi((i, position) => {
      if widths[i] == 0.0 {
        0.0
      } else {
        (-position).max(-initial_step)
      }
    })
    let high = positions.mapi((i, position) => {
      if widths[i] == 0.0 {
        0.0
      } else {
        (1.0 - position).min(initial_step)
      }
    })
    let mut largest_gradient = 0.0
    for value in gradient {
      largest_gradient = largest_gradient.max(value.abs())
    }
    let penalty = (10.0 * largest_gradient).max(10.0)
    if !penalty.is_finite() {
      raise OptimizeError::NumericalFailure("CCSA penalty overflow")
    }
    let mut accepted = false
    for _ in 0..<max_inner_iterations {
      let model : CcsaqModel = {
        gradient,
        constraint_values: constants,
        constraint_gradients: rows,
        lower_step: low,
        upper_step: high,
        curvature,
        shape: if moving_asymptotes {
          MovingAsymptotes(asymptotes)
        } else {
          Quadratic
        },
      }
      let direction = ccsaq_subproblem(model, penalty, max_dual_sweeps)
      let mut norm = 0.0
      let trial_x = current.x.copy()
      for i in 0..<widths.length() {
        if widths[i] > 0.0 {
          let fraction = (positions[i] + direction[i]).clamp(min=0.0, max=1.0)
          trial_x[i] = (lo[i] + widths[i] * fraction).clamp(
            min=lo[i],
            max=hi[i],
          )
          direction[i] = (trial_x[i] - current.x[i]) / widths[i]
        }
        norm = norm.max(direction[i].abs())
      }
      if norm <= step_tolerance || trial_x == current.x {
        return ccsaq_result(
          best,
          feasibility_tolerance,
          iteration,
          evaluations,
          StepStagnation,
        )
      }
      let trial_state = constrained_evaluate(
        objective,
        trial_x[:],
        Some((0, count)),
      )
      evaluations += 1
      let trial : CcsaqPoint = {
        x: trial_x,
        state: trial_state,
        violation: ccsaq_violation(trial_state),
      }
      if ccsaq_better(trial, best, feasibility_tolerance) {
        best = trial
      }
      if evaluations >= max_evaluations {
        return ccsaq_result(
          best,
          feasibility_tolerance,
          iteration,
          evaluations,
          MaxEvaluations,
        )
      }
      let objective_model = model.objective(current.state.value, direction[:])
      let mut conservative = trial_state.value - objective_model <=
        1.0e-12 * trial_state.value.abs().max(objective_model.abs()).max(1.0)
      for i in 0..<count {
        let actual = -trial_state.constraints.inequalities[i] / scales[i] -
          feasibility_tolerance / scales[i]
        let predicted = model.constraint(i, direction[:])
        if !actual.is_finite() {
          raise OptimizeError::NumericalFailure(
            "CCSA constraint value overflow",
          )
        }
        if actual - predicted >
          1.0e-12 * actual.abs().max(predicted.abs()).max(1.0) {
          conservative = false
        }
      }
      if conservative &&
        ccsaq_merit(trial, scales[:], feasibility_tolerance, penalty) <
        ccsaq_merit(current, scales[:], feasibility_tolerance, penalty) {
        if moving_asymptotes {
          for i in 0..<direction.length() {
            if (direction[i] > 0.0 && previous_step[i] > 0.0) ||
              (direction[i] < 0.0 && previous_step[i] < 0.0) {
              asymptotes[i] = (1.2 * asymptotes[i]).min(10.0)
            } else if (direction[i] > 0.0 && previous_step[i] < 0.0) ||
              (direction[i] < 0.0 && previous_step[i] > 0.0) {
              asymptotes[i] = (0.7 * asymptotes[i]).max(1.01 * initial_step)
            }
            previous_step[i] = direction[i]
          }
        }
        current = trial
        curvature = (curvature * 0.5).max(1.0e-12)
        accepted = true
        break
      }
      curvature *= 10.0
      if !curvature.is_finite() {
        raise OptimizeError::NumericalFailure("CCSA curvature overflow")
      }
    }
    if !accepted {
      raise OptimizeError::NumericalFailure(
        "CCSA failed to obtain a conservative improving step",
      )
    }
  }
  ccsaq_result(
    best,
    feasibility_tolerance,
    max_iterations,
    evaluations,
    MaxIterations,
  )
}
