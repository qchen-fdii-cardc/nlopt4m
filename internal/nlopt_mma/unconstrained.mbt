// Adapted from NLopt 2.11.0 src/algs/mma/mma.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum UnconstrainedStop {
  EvaluationLimit
  StopValue
  FunctionTolerance
  ParameterTolerance
}

///|
pub(all) struct UnconstrainedResult {
  point : Array[Double]
  value : Double
  evaluations : Int32
  stop : UnconstrainedStop
}

///|
fn unconstrained_sample(
  evaluate : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  point : ArrayView[Double],
) -> (Double, Array[Double]) raise {
  let (value, gradient) = evaluate(point)
  if !value.is_finite() ||
    gradient.length() != point.length() ||
    gradient.any(component => !component.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "invalid CCSA objective or gradient",
    )
  }
  (value, gradient)
}

///|
fn unconstrained_result(
  point : Array[Double],
  value : Double,
  evaluations : Int32,
  stop : UnconstrainedStop,
) -> UnconstrainedResult {
  { point, value, evaluations, stop, }
}

///|
fn mma_function_stopped(
  current : Double,
  previous : Double,
  relative : Double,
  absolute : Double,
) -> Bool {
  let difference = (current - previous).abs()
  difference < absolute ||
  difference < relative * (current.abs() + previous.abs()) * 0.5 ||
  (relative > 0.0 && current == previous)
}

///|
fn mma_parameter_stopped(
  current : ArrayView[Double],
  previous : ArrayView[Double],
  relative : Double,
  absolute : ArrayView[Double]?,
) -> Bool {
  let mut distance = 0.0
  let mut norm = 0.0
  for j in 0..<current.length() {
    distance += (current[j] - previous[j]).abs()
    norm += current[j].abs()
  }
  if distance < relative * norm {
    return true
  }
  if absolute is Some(values) {
    for j in 0..<current.length() {
      if (current[j] - previous[j]).abs() >= values[j] {
        return false
      }
    }
    return true
  }
  false
}

///|
fn mma_update_sigma(
  sigma : Array[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  current : ArrayView[Double],
  previous : ArrayView[Double],
  previous_previous : ArrayView[Double],
  minimum_relative : Double,
) -> Unit raise @common.OptimizeError {
  for j in 0..<sigma.length() {
    let progress = (current[j] - previous[j]) *
      (previous[j] - previous_previous[j])
    let factor = if progress < 0.0 {
      0.7
    } else if progress > 0.0 {
      1.2
    } else {
      1.0
    }
    sigma[j] *= factor
    if !lower[j].is_inf() && !upper[j].is_inf() {
      let width = upper[j] - lower[j]
      sigma[j] = sigma[j].min(10.0 * width).max(minimum_relative * width)
    }
    if !sigma[j].is_finite() {
      raise @common.OptimizeError::NumericalFailure("CCSA scale overflow")
    }
  }
}

///|
/// NLopt's default unconstrained MMA iteration, used to minimize its dual.
pub fn unconstrained_minimize(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  evaluate : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  max_evaluations~ : Int32,
  stop_value? : Double,
  ftol_relative~ : Double = 0.0,
  ftol_absolute~ : Double = 0.0,
  xtol_relative~ : Double = 0.0,
  xtol_absolute? : ArrayView[Double],
  quadratic~ : Bool = false,
) -> UnconstrainedResult raise {
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    max_evaluations <= 0 ||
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
    Some(tolerances) =>
      if tolerances.length() != n ||
        tolerances.any(value => !value.is_finite() || value < 0.0) {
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
  let (initial_value, initial_gradient) = unconstrained_sample(evaluate, point)
  let mut value = initial_value
  let mut gradient = initial_gradient.copy()
  let mut current = point.copy()
  let mut previous = point.copy()
  let mut previous_previous = point.copy()
  let mut current_value = value
  let mut evaluations = 1
  let mut iteration = 0
  let mut rho = 1.0
  for ;; {
    if evaluations >= max_evaluations {
      return unconstrained_result(point, value, evaluations, EvaluationLimit)
    }
    if stop_value is Some(target) && value < target {
      return unconstrained_result(point, value, evaluations, StopValue)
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
        objective: value,
        objective_gradient: gradient,
        rho,
        constraints: [],
        constraint_gradients: [],
        constraint_rho: [],
      }
      let candidate = if quadratic {
        quadratic_dual_evaluate(model, [])
      } else {
        dual_evaluate(model, [])
      }
      current = candidate.point
      let (trial_value, trial_gradient) = unconstrained_sample(
        evaluate, current,
      )
      current_value = trial_value
      evaluations += 1
      let inner_done = candidate.objective_model >= current_value
      if current_value < value {
        value = current_value
        point = current.copy()
        gradient = trial_gradient.copy()
      }
      if evaluations >= max_evaluations {
        return unconstrained_result(point, value, evaluations, EvaluationLimit)
      }
      if stop_value is Some(target) && value < target {
        return unconstrained_result(point, value, evaluations, StopValue)
      }
      if inner_done {
        break
      }
      if candidate.model_weight <= 0.0 {
        raise @common.OptimizeError::NumericalFailure(
          "CCSA nonconservative model has zero weight",
        )
      }
      rho = (10.0 * rho).min(
        1.1 *
        (
          rho +
          (current_value - candidate.objective_model) / candidate.model_weight
        ),
      )
      if !rho.is_finite() {
        raise @common.OptimizeError::NumericalFailure("CCSA rho overflow")
      }
    }
    if mma_parameter_stopped(current, previous, xtol_relative, xtol_absolute) {
      return unconstrained_result(point, value, evaluations, ParameterTolerance)
    }
    if mma_function_stopped(
        current_value, previous_value, ftol_relative, ftol_absolute,
      ) {
      return unconstrained_result(point, value, evaluations, FunctionTolerance)
    }
    rho = (0.1 * rho).max(1.0e-5)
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
