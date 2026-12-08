// Adapted from NLopt 2.11.0 src/algs/mma/mma.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct ConstrainedSample {
  objective : Double
  gradient : Array[Double]
  constraints : Array[Double]
  constraint_gradients : Array[Array[Double]]
}

///|
pub(all) struct ConstrainedResult {
  point : Array[Double]
  sample : ConstrainedSample
  evaluations : Int32
  stop : UnconstrainedStop
}

///|
fn constrained_sample(
  evaluate : (ArrayView[Double]) -> ConstrainedSample raise,
  point : ArrayView[Double],
  m : Int32,
  quadratic : Bool,
) -> ConstrainedSample raise {
  let sample = evaluate(point)
  let n = point.length()
  if !sample.objective.is_finite() ||
    sample.gradient.length() != n ||
    sample.gradient.any(value => !value.is_finite()) ||
    sample.constraints.length() != m ||
    sample.constraint_gradients.length() != m {
    raise @common.OptimizeError::NumericalFailure("invalid CCSA callback data")
  }
  for i in 0..<m {
    if (
        !sample.constraints[i].is_finite() &&
        (quadratic || !sample.constraints[i].is_nan())
      ) ||
      sample.constraint_gradients[i].length() != n ||
      (
        !sample.constraints[i].is_nan() &&
        sample.constraint_gradients[i].any(value => !value.is_finite())
      ) {
      raise @common.OptimizeError::NumericalFailure(
        "invalid CCSA constraint data",
      )
    }
  }
  {
    objective: sample.objective,
    gradient: sample.gradient.copy(),
    constraints: sample.constraints.copy(),
    constraint_gradients: [
      for gradient in sample.constraint_gradients => gradient.copy()
    ],
  }
}

///|
fn constrained_result(
  point : Array[Double],
  sample : ConstrainedSample,
  evaluations : Int32,
  stop : UnconstrainedStop,
) -> ConstrainedResult {
  { point, sample, evaluations, stop, }
}

///|
/// Default NLopt MMA with one or more `c(x) <= 0` constraints.
pub fn constrained_minimize(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  tolerances : ArrayView[Double],
  evaluate : (ArrayView[Double]) -> ConstrainedSample raise,
  max_evaluations~ : Int32,
  stop_value? : Double,
  ftol_relative~ : Double = 0.0,
  ftol_absolute~ : Double = 0.0,
  xtol_relative~ : Double = 0.0,
  xtol_absolute? : ArrayView[Double],
  quadratic~ : Bool = false,
) -> ConstrainedResult raise {
  let n = initial.length()
  let m = tolerances.length()
  if n == 0 ||
    m == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    max_evaluations <= 0 ||
    tolerances.any(value => !value.is_finite() || value < 0.0) ||
    !ftol_relative.is_finite() ||
    !ftol_absolute.is_finite() ||
    !xtol_relative.is_finite() ||
    ftol_relative < 0.0 ||
    ftol_absolute < 0.0 ||
    xtol_relative < 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid CCSA stopping parameters",
    )
  }
  match stop_value {
    Some(value) if !value.is_finite() =>
      raise @common.OptimizeError::InvalidInput("invalid CCSA stop value")
    _ => ()
  }
  match xtol_absolute {
    Some(values) =>
      if values.length() != n ||
        values.any(value => !value.is_finite() || value < 0.0) {
        raise @common.OptimizeError::InvalidInput(
          "invalid CCSA parameter tolerances",
        )
      }
    None => ()
  }
  let sigma = Array::make(n, 0.0)
  for j in 0..<n {
    if !initial[j].is_finite() ||
      lower[j].is_nan() ||
      upper[j].is_nan() ||
      initial[j] < lower[j] ||
      initial[j] > upper[j] {
      raise @common.OptimizeError::InvalidInput("invalid CCSA initial bounds")
    }
    sigma[j] = if lower[j].is_inf() || upper[j].is_inf() {
      1.0
    } else {
      0.5 * (upper[j] - lower[j])
    }
    if !sigma[j].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "CCSA initial scale overflow",
      )
    }
  }
  let mut point = initial.to_owned()
  let mut sample = constrained_sample(evaluate, point, m, quadratic)
  let mut current = point.copy()
  let mut previous = point.copy()
  let mut previous_previous = point.copy()
  let mut current_value = sample.objective
  let mut evaluations = 1
  let mut iteration = 0
  let mut rho = 1.0
  let constraint_rho = Array::make(m, 1.0)
  let mut multipliers = Array::make(m, 0.0)
  let dual_lower = Array::make(m, 0.0)
  let mut feasible = true
  let mut infeasibility = 0.0
  for constraint in sample.constraints {
    if !constraint.is_nan() && constraint > 0.0 {
      feasible = false
      infeasibility = infeasibility.max(constraint)
    }
  }
  let infinity = 1.0 / 0.0
  let mut dual_upper = Array::make(m, if feasible { infinity } else { 1.0e40 })
  for ;; {
    if evaluations >= max_evaluations {
      return constrained_result(point, sample, evaluations, EvaluationLimit)
    }
    if feasible && stop_value is Some(target) && sample.objective < target {
      return constrained_result(point, sample, evaluations, StopValue)
    }
    let previous_value = current_value
    iteration += 1
    if iteration > 1 {
      previous_previous = previous
    }
    previous = current.copy()
    for ;; {
      let model : DualModel = {
        point,
        lower: lower.to_owned(),
        upper: upper.to_owned(),
        sigma,
        objective: sample.objective,
        objective_gradient: sample.gradient,
        rho,
        constraints: sample.constraints,
        constraint_gradients: sample.constraint_gradients,
        constraint_rho,
      }
      let dual = unconstrained_minimize(
        multipliers,
        dual_lower,
        dual_upper,
        y => {
          let result = if quadratic {
            quadratic_dual_evaluate(model, y)
          } else {
            dual_evaluate(model, y)
          }
          (result.value, result.gradient)
        },
        max_evaluations=100000,
        ftol_relative=1.0e-14,
      )
      multipliers = dual.point
      let candidate = if quadratic {
        quadratic_dual_evaluate(model, multipliers)
      } else {
        dual_evaluate(model, multipliers)
      }
      current = candidate.point
      let trial = constrained_sample(evaluate, current, m, quadratic)
      current_value = trial.objective
      evaluations += 1
      let mut feasible_current = true
      let mut infeasibility_current = 0.0
      let mut new_infeasible_constraint = false
      let mut inner_done = candidate.objective_model >= current_value
      for i in 0..<m {
        let constraint = trial.constraints[i]
        if !constraint.is_nan() {
          feasible_current = feasible_current && constraint <= tolerances[i]
          if !sample.constraints[i].is_nan() {
            inner_done = inner_done &&
              candidate.constraint_models[i] >= constraint
          } else if constraint > 0.0 {
            new_infeasible_constraint = true
          }
          infeasibility_current = infeasibility_current.max(constraint)
        }
      }
      if (
          current_value < sample.objective &&
          (inner_done || feasible_current || !feasible)
        ) ||
        (!feasible && infeasibility_current < infeasibility) {
        point = current.copy()
        sample = trial
        infeasibility = infeasibility_current
        if infeasibility_current == 0.0 {
          if !feasible {
            dual_upper = Array::make(m, infinity)
          }
          feasible = true
        } else if new_infeasible_constraint {
          feasible = false
        }
      }
      if evaluations >= max_evaluations {
        return constrained_result(point, sample, evaluations, EvaluationLimit)
      }
      if feasible && stop_value is Some(target) && sample.objective < target {
        return constrained_result(point, sample, evaluations, StopValue)
      }
      if inner_done {
        break
      }
      if candidate.model_weight <= 0.0 {
        raise @common.OptimizeError::NumericalFailure(
          "CCSA nonconservative model has zero weight",
        )
      }
      if current_value > candidate.objective_model {
        rho = (10.0 * rho).min(
          1.1 *
          (
            rho +
            (current_value - candidate.objective_model) / candidate.model_weight
          ),
        )
      }
      for i in 0..<m {
        let constraint = trial.constraints[i]
        if !constraint.is_nan() && constraint > candidate.constraint_models[i] {
          constraint_rho[i] = (10.0 * constraint_rho[i]).min(
            1.1 *
            (
              constraint_rho[i] +
              (constraint - candidate.constraint_models[i]) /
              candidate.model_weight
            ),
          )
        }
      }
      if !rho.is_finite() || constraint_rho.any(value => !value.is_finite()) {
        raise @common.OptimizeError::NumericalFailure("CCSA rho overflow")
      }
    }
    if mma_parameter_stopped(current, previous, xtol_relative, xtol_absolute) {
      return constrained_result(point, sample, evaluations, ParameterTolerance)
    }
    if mma_function_stopped(
        current_value, previous_value, ftol_relative, ftol_absolute,
      ) {
      return constrained_result(point, sample, evaluations, FunctionTolerance)
    }
    rho = (0.1 * rho).max(1.0e-5)
    for i in 0..<m {
      constraint_rho[i] = (0.1 * constraint_rho[i]).max(1.0e-5)
    }
    if iteration > 1 {
      mma_update_sigma(
        sigma,
        lower,
        upper,
        current,
        previous,
        previous_previous,
        if quadratic {
          1.0e-8
        } else {
          0.01
        },
      )
    }
  }
}
