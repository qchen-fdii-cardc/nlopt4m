// Adapted from NLopt 2.11.0 src/algs/praxis/praxis.c (min_).
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct LineSearchInput {
  value : Double
  curvature : Double
  step : Double
  step_value : Double
  step_value_known : Bool
  point_norm : Double
  minimum_curvature : Double
  previous_step : Double
  tolerance : Double
  maximum_step : Double
  retries : Int32
}

///|
pub(all) struct LineSearchResult {
  value : Double
  curvature : Double
  step : Double
}

///|
fn line_initial_trial_size(input : LineSearchInput) -> Double {
  let epsilon = 2.2204460492503131e-16
  let small = epsilon * epsilon
  let m2 = epsilon.sqrt()
  let m4 = m2.sqrt()
  let unknown_curvature = input.curvature < epsilon
  let temp = if unknown_curvature {
    input.minimum_curvature
  } else {
    input.curvature
  }
  let mut trial_size = m4 *
    (input.value.abs() / temp + input.point_norm * input.previous_step).sqrt() +
    m2 * input.previous_step
  let limit = m4 * input.point_norm + input.tolerance
  if unknown_curvature && trial_size > limit {
    trial_size = limit
  }
  trial_size.max(small).min(input.maximum_step * 0.01)
}

///|
/// NLopt PRAXIS's one-dimensional parabolic search. The callback evaluates
/// the linear or curved path at the given step and handles stopping.
pub fn line_search(
  evaluate : (Double) -> Double raise,
  input : LineSearchInput,
) -> LineSearchResult raise {
  let epsilon = 2.2204460492503131e-16
  let small = epsilon * epsilon
  let saved_step = input.step
  let saved_value = input.step_value
  let f0 = input.value
  let mut step = input.step
  let mut f1 = input.step_value
  let mut curvature = input.curvature
  let mut minimum_step = 0.0
  let mut minimum_value = f0
  let mut unknown_curvature = curvature < epsilon
  let trial_size = line_initial_trial_size(input)
  if input.step_value_known && f1 <= minimum_value {
    minimum_step = step
    minimum_value = f1
  }
  if !input.step_value_known || step.abs() < trial_size {
    step = if step < 0.0 { -trial_size } else { trial_size }
    f1 = evaluate(step)
  }
  if f1 <= minimum_value {
    minimum_step = step
    minimum_value = f1
  }
  let mut retries = 0
  let mut second_step = 0.0
  let mut second_value = 0.0
  for ;; {
    if unknown_curvature {
      second_step = if f0 >= f1 { step * 2.0 } else { -step }
      second_value = evaluate(second_step)
      if second_value <= minimum_value {
        minimum_step = second_step
        minimum_value = second_value
      }
      curvature = (second_step * (f1 - f0) - step * (second_value - f0)) /
        (step * second_step * (step - second_step))
    }
    let derivative = (f1 - f0) / step - step * curvature
    unknown_curvature = true
    second_step = if curvature > small {
      derivative * -0.5 / curvature
    } else if derivative >= 0.0 {
      -input.maximum_step
    } else {
      input.maximum_step
    }
    second_step = second_step.max(-input.maximum_step).min(input.maximum_step)
    let mut recalculate = false
    for ;; {
      second_value = evaluate(second_step)
      if retries >= input.retries || second_value <= f0 {
        break
      }
      retries += 1
      if f0 < f1 && step * second_step > 0.0 {
        recalculate = true
        break
      }
      second_step *= 0.5
    }
    if recalculate {
      continue
    }
    break
  }
  if second_value > minimum_value {
    second_step = minimum_step
  } else {
    minimum_value = second_value
  }
  if (second_step * (second_step - step)).abs() > small {
    curvature = (second_step * (f1 - f0) - step * (minimum_value - f0)) /
      (step * second_step * (step - second_step))
  } else if retries > 0 {
    curvature = 0.0
  }
  curvature = curvature.max(small)
  if saved_value < minimum_value {
    { value: saved_value, curvature, step: saved_step, }
  } else {
    { value: minimum_value, curvature, step: second_step, }
  }
}
