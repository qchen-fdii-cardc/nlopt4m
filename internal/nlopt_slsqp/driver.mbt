// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c and src/util/stop.c.
// The corresponding BSD and MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum SlsqpStop {
  Success
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
  RoundoffLimited
  Incompatible
  SubproblemIterationLimit
  IterationLimit
}

///|
pub(all) struct SlsqpResult {
  point : Array[Double]
  value : Double
  constraint_violation : Double
  feasible : Bool
  evaluations : Int32
  iterations : Int32
  stop : SlsqpStop
}

///|
fn slsqp_function_stopped(
  current : Double,
  previous : Double,
  relative : Double,
  absolute : Double,
) -> Bool {
  if previous.is_inf() {
    return false
  }
  let delta = (current - previous).abs()
  delta < absolute ||
  delta < relative * (current.abs() + previous.abs()) * 0.5 ||
  (relative > 0.0 && current == previous)
}

///|
fn slsqp_parameter_stopped(
  current : ArrayView[Double],
  previous : ArrayView[Double],
  relative : Double,
  absolute : ArrayView[Double],
) -> Bool {
  let mut delta = 0.0
  let mut norm = 0.0
  for i in 0..<current.length() {
    delta += (current[i] - previous[i]).abs()
    norm += current[i].abs()
  }
  if delta < relative * norm {
    return true
  }
  for i in 0..<current.length() {
    if (current[i] - previous[i]).abs() >= absolute[i] {
      return false
    }
  }
  true
}

///|
fn slsqp_feasibility(
  sample : SlsqpEvaluation,
  equalities : Int32,
  tolerances : ArrayView[Double],
) -> (Bool, Double) {
  let mut feasible = true
  let mut violation = 0.0
  for i in 0..<sample.constraints.length() {
    let residual = if i < equalities {
      sample.constraints[i].abs()
    } else {
      (-sample.constraints[i]).max(0.0)
    }
    feasible = feasible && residual <= tolerances[i]
    violation = violation.max(residual)
  }
  (feasible, violation)
}

///|
/// Run NLopt's SLSQP stopping and best-point selection around the core.
pub fn minimize(
  evaluate : (ArrayView[Double]) -> SlsqpEvaluation raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  equalities : Int32,
  tolerances : ArrayView[Double],
  max_evaluations : Int32,
  stop_value : Double?,
  ftol_relative : Double,
  ftol_absolute : Double,
  xtol_relative : Double,
  xtol_absolute : ArrayView[Double],
) -> SlsqpResult raise {
  if max_evaluations <= 0 ||
    tolerances.any(x => !x.is_finite() || x < 0.0) ||
    !ftol_relative.is_finite() ||
    !ftol_absolute.is_finite() ||
    !xtol_relative.is_finite() ||
    ftol_relative < 0.0 ||
    ftol_absolute < 0.0 ||
    xtol_relative < 0.0 ||
    xtol_absolute.length() != initial.length() ||
    xtol_absolute.any(x => !x.is_finite() || x < 0.0) {
    raise @common.OptimizeError::InvalidInput("invalid SLSQP stopping options")
  }
  if stop_value is Some(value) && !value.is_finite() {
    raise @common.OptimizeError::InvalidInput("invalid SLSQP stop value")
  }
  let state = SlsqpState::new(
    initial,
    lower,
    upper,
    tolerances.length(),
    equalities,
    0.0,
    0,
  )
  let mut current = initial.to_owned()
  let mut sample = evaluate(current)
  state.validate_evaluation(sample, true)
  let (initial_feasible, initial_violation) = slsqp_feasibility(
    sample, equalities, tolerances,
  )
  let mut best = current.copy()
  let mut best_value = sample.value
  let mut best_feasible = initial_feasible
  let mut best_violation = initial_violation
  let mut evaluations = 1
  let mut previous_value = 1.0 / 0.0
  let mut previous_point = current.copy()
  let mut previous_request : SlsqpRequest? = None
  let mut stop : SlsqpStop? = None
  if evaluations >= max_evaluations {
    stop = Some(EvaluationLimit)
  } else if best_feasible && stop_value is Some(target) && best_value < target {
    stop = Some(StopValue)
  }
  for ;; {
    if stop is Some(reason) {
      return {
        point: best,
        value: best_value,
        constraint_violation: best_violation,
        feasible: best_feasible,
        evaluations,
        iterations: state.iterations(),
        stop: reason,
      }
    }
    let request = state.advance(sample)
    match request {
      Converged => stop = Some(Success)
      Incompatible => stop = Some(Incompatible)
      RankDeficientEquality
      | RankDeficientInequalityObjective
      | RankDeficientUnconstrainedObjective => stop = Some(RoundoffLimited)
      SubproblemIterationLimit => stop = Some(SubproblemIterationLimit)
      IterationLimit => stop = Some(IterationLimit)
      PositiveDirectionalDerivative => {
        let (feasible, _) = slsqp_feasibility(sample, equalities, tolerances)
        stop = if feasible &&
          slsqp_function_stopped(
            sample.value,
            state.f0,
            ftol_relative * 10.0,
            ftol_absolute * 10.0,
          ) {
          Some(FunctionTolerance)
        } else if feasible &&
          slsqp_parameter_stopped(
            current,
            state.old_x,
            xtol_relative * 10.0,
            xtol_absolute,
          ) {
          Some(ParameterTolerance)
        } else {
          Some(RoundoffLimited)
        }
      }
      ValuesAndGradient | Values | Gradient => {
        current = state.point()
        if !(request is Gradient && previous_request is Some(ValuesAndGradient)) {
          sample = evaluate(current)
          state.validate_evaluation(sample, true)
          evaluations += 1
        }
        let (feasible, violation) = slsqp_feasibility(
          sample, equalities, tolerances,
        )
        if (sample.value < best_value && (feasible || !best_feasible)) ||
          (!best_feasible && violation < best_violation) {
          best = current.copy()
          best_value = sample.value
          best_feasible = feasible
          best_violation = violation
        }
        if request is Gradient {
          if !previous_value.is_inf() && feasible {
            if slsqp_function_stopped(
                sample.value,
                previous_value,
                ftol_relative,
                ftol_absolute,
              ) {
              stop = Some(FunctionTolerance)
            } else if slsqp_parameter_stopped(
                current, previous_point, xtol_relative, xtol_absolute,
              ) {
              stop = Some(ParameterTolerance)
            }
          }
          previous_value = sample.value
          previous_point = current.copy()
        }
        if evaluations >= max_evaluations {
          stop = Some(EvaluationLimit)
        } else if best_feasible &&
          stop_value is Some(target) &&
          best_value < target {
          stop = Some(StopValue)
        }
        previous_request = Some(request)
      }
    }
  }
}
