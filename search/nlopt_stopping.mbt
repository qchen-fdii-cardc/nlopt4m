///|
fn nlopt_validate_tolerances(
  n : Int32,
  step_tolerance : @common.Tolerance?,
  value_tolerance : @common.Tolerance?,
  absolute_step_tolerances : Array[Double]?,
  step_weights : Array[Double]?,
  algorithm : String,
) -> Unit raise OptimizeError {
  @support.validate_tolerance(step_tolerance)
  @support.validate_tolerance(value_tolerance)
  if absolute_step_tolerances is Some(tolerances) &&
    (
      tolerances.length() != n ||
      tolerances.any(value => !value.is_finite() || value < 0.0) ||
      (step_tolerance is Some(tolerance) && tolerance.absolute > 0.0)
    ) {
    raise OptimizeError::InvalidInput(
      "invalid \{algorithm} coordinate tolerances",
    )
  }
  if step_weights is Some(weights) &&
    (
      weights.length() != n ||
      weights.any(value => !value.is_finite() || value < 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid \{algorithm} coordinate weights")
  }
}

///|
fn nlopt_stop_function(
  value : Double,
  previous : Double,
  target_value : Double?,
  tolerance : @common.Tolerance?,
) -> Bool {
  if target_value is Some(target) && value <= target {
    return true
  }
  match tolerance {
    Some(tolerance) => {
      let difference = (value - previous).abs()
      difference < tolerance.absolute ||
      difference < tolerance.relative * (value.abs() + previous.abs()) * 0.5 ||
      (tolerance.relative > 0.0 && value == previous)
    }
    None => false
  }
}

///|
fn nlopt_stop_coordinates(
  point : ArrayView[Double],
  previous : ArrayView[Double],
  axes : ArrayView[Int32],
  step_tolerance : @common.Tolerance?,
  absolute_step_tolerances : Array[Double]?,
  step_weights : Array[Double]?,
) -> Bool {
  let relative = match step_tolerance {
    Some(tolerance) => tolerance.relative
    None => 0.0
  }
  let common_absolute = match step_tolerance {
    Some(tolerance) => tolerance.absolute
    None => 0.0
  }
  let mut delta_norm = 0.0
  let mut point_norm = 0.0
  let mut absolute_reached = true
  for i, axis in axes {
    let delta = (point[axis] - previous[axis]).abs()
    let weight = match step_weights {
      Some(weights) => weights[i]
      None => 1.0
    }
    delta_norm += weight * delta
    point_norm += weight * point[axis].abs()
    let absolute = match absolute_step_tolerances {
      Some(tolerances) => tolerances[axis]
      None => common_absolute
    }
    if delta >= absolute {
      absolute_reached = false
    }
  }
  delta_norm < relative * point_norm || absolute_reached
}
