// Adapted from NLopt 2.11.0 src/algs/praxis/praxis.c (flin_ and quad_).
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct QuadState {
  x : Array[Double]
  q0 : Array[Double]
  q1 : Array[Double]
  mut value : Double
  mut q1_value : Double
  mut previous_distance : Double
  mut line_searches : Int32
}

///|
pub(all) suberror QuadStop {
  QuadStop
}

///|
fn quad_weights(
  step : Double,
  previous_distance : Double,
  distance : Double,
) -> (Double, Double, Double) {
  let a = step *
    (step - distance) /
    (previous_distance * (previous_distance + distance))
  let b = (step + previous_distance) *
    (distance - step) /
    (previous_distance * distance)
  let c = step *
    (step + previous_distance) /
    (distance * (previous_distance + distance))
  (a, b, c)
}

///|
/// Perform the NLopt PRAXIS parabolic extrapolation. The callback evaluates
/// and accounts for trial points. QuadStop reproduces NLopt's ignored stop
/// status inside quad_; other callback errors propagate.
pub fn quad(
  state : QuadState,
  evaluate : (ArrayView[Double]) -> Double raise,
  minimum_curvature : Double,
  previous_step : Double,
  tolerance : Double,
  maximum_step : Double,
) -> Unit raise {
  let n = state.x.length()
  if n == 0 || state.q0.length() != n || state.q1.length() != n {
    abort("PRAXIS curve points must have the same nonzero dimension")
  }
  let old_value = state.value
  state.value = state.q1_value
  state.q1_value = old_value
  let mut distance = 0.0
  for i in 0..<n {
    let old_x = state.x[i]
    let old_q1 = state.q1[i]
    state.x[i] = old_q1
    state.q1[i] = old_x
    let difference = old_x - old_q1
    distance += difference * difference
  }
  distance = distance.sqrt()
  let (a, b, c) = if state.previous_distance > 0.0 &&
    distance > 0.0 &&
    state.line_searches.to_int64() >= n.to_int64() * 3L * n.to_int64() {
    let mut norm = 0.0
    for coordinate in state.x {
      norm += coordinate * coordinate
    }
    let input : LineSearchInput = {
      value: state.value,
      curvature: 0.0,
      step: distance,
      step_value: state.q1_value,
      step_value_known: true,
      point_norm: norm.sqrt(),
      minimum_curvature,
      previous_step,
      tolerance,
      maximum_step,
      retries: 2,
    }
    let selected_step = try {
      let result = line_search(
        step => {
          let (a, b, c) = quad_weights(step, state.previous_distance, distance)
          let point = [
            for i in 0..<n => a * state.q0[i] + b * state.x[i] + c * state.q1[i]
          ]
          evaluate(point[:])
        },
        input,
      )
      state.line_searches += 1
      state.value = result.value
      result.step
    } catch {
      QuadStop => distance.max(line_initial_trial_size(input))
      error => raise error
    }
    quad_weights(selected_step, state.previous_distance, distance)
  } else {
    state.value = state.q1_value
    (0.0, 0.0, 1.0)
  }
  state.previous_distance = distance
  for i in 0..<n {
    let old_q0 = state.q0[i]
    state.q0[i] = state.x[i]
    state.x[i] = a * old_q0 + b * state.x[i] + c * state.q1[i]
  }
}
