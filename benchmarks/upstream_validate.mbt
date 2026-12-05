///|
fn validate_imported_point(
  record : RunRecord,
  point : ScoredPoint,
  lower : Double,
  upper : Double,
) -> Unit raise BenchmarkError {
  if point.x.length() != record.dimension ||
    point.x.any(v => !v.is_finite()) ||
    !point.observed_value.is_finite() ||
    !point.true_value.is_finite() {
    raise BenchmarkError::InvalidInput("invalid noisy point")
  }
  let base = match record.transformation {
    None => point.x
    Some(t) => instance_point(record.problem, t, point.x[:])
  }
  let value = objective_value(record.problem, base[:])
  let is_feasible = point.x.all(x => x >= lower && x <= upper) &&
    feasible(record.problem, base[:])
  if !value.is_finite() ||
    (value - point.true_value).abs() > 1.0e-10 * (1.0 + value.abs()) ||
    is_feasible != point.feasible {
    raise BenchmarkError::InvalidInput(
      "noisy point score disagrees with problem",
    )
  }
}

///|
fn validate_imported_run(
  record : RunRecord,
  schema_version : Int32,
) -> Unit raise BenchmarkError {
  let (dimension, lower, upper) = problem_parameters(
    record.problem,
    record.dimension,
  )
  if dimension != record.dimension {
    raise BenchmarkError::InvalidInput("invalid fixed problem dimension")
  }
  if record.transformation is Some(t) {
    validate_transformation(t, record.problem, dimension, lower, upper)
  }
  if schema_version < 1 ||
    schema_version > 3 ||
    (schema_version == 1 && record.transformation is Some(_)) ||
    record.budget < 1 ||
    record.evaluations < 0 ||
    record.evaluations > record.budget ||
    record.gradient_calls < 0 ||
    !record.seconds.is_finite() ||
    record.seconds < 0.0 ||
    !record.target_value.is_finite() ||
    !record.reference_value.is_finite() {
    raise BenchmarkError::InvalidInput("invalid benchmark accounting")
  }
  match (record.best_value, record.best_x) {
    (None, None) => ()
    (Some(value), Some(x)) if value.is_finite() &&
      x.length() == dimension &&
      x.all(v => v.is_finite()) => ()
    _ => raise BenchmarkError::InvalidInput("invalid best point")
  }
  match (record.hit_evaluation, record.hit_seconds) {
    (None, None) => ()
    (Some(hit), Some(time)) if hit > 0 &&
      hit <= record.evaluations &&
      time.is_finite() &&
      time >= 0.0 &&
      time <= record.seconds &&
      record.best_value is Some(best) &&
      best <= record.target_value => ()
    _ => raise BenchmarkError::InvalidInput("invalid target-hit accounting")
  }
  let mut previous : HistoryEntry? = None
  let mut hit_found = false
  for h in record.history {
    if h.evaluation < 1 ||
      h.evaluation > record.evaluations ||
      !h.seconds.is_finite() ||
      h.seconds < 0.0 ||
      h.seconds > record.seconds ||
      !h.best_value.is_finite() ||
      (
        previous is Some(p) &&
        (
          h.evaluation <= p.evaluation ||
          h.seconds < p.seconds ||
          h.best_value >= p.best_value
        )
      ) {
      raise BenchmarkError::InvalidInput("invalid target history")
    }
    if record.hit_evaluation is Some(hit) &&
      record.hit_seconds is Some(time) &&
      h.evaluation == hit &&
      h.seconds == time &&
      h.best_value <= record.target_value {
      hit_found = true
    }
    previous = Some(h)
  }
  let history_best = previous.map(h => h.best_value)
  if history_best != record.best_value ||
    (record.hit_evaluation is Some(_) && !hit_found) {
    raise BenchmarkError::InvalidInput(
      "history disagrees with best or target hit",
    )
  }
  if record.noise is Some(noise) {
    let expected_seed = instance_rng(
        noise.seed ^
        instance_identity(record.problem, dimension) ^
        0xe7037ed1a0b428dbUL,
      ).uint64() ^
      record.seed
    if schema_version != 3 ||
      !noise.standard_deviation.is_finite() ||
      noise.standard_deviation <= 0.0 ||
      record.noise_stream_seed != Some(expected_seed) ||
      record.noise_draws < 0 ||
      record.noise_draws > record.evaluations ||
      (record.error is None && record.noise_draws != record.evaluations) ||
      record.validation_evaluations !=
      (if record.recommendation is Some(_) { 1 } else { 0 }) {
      raise BenchmarkError::InvalidInput(
        "invalid noise configuration or accounting",
      )
    }
    if record.recommendation is Some(point) {
      validate_imported_point(record, point, lower, upper)
    }
    if record.observed_best is Some(observation) {
      validate_imported_point(record, observation.point, lower, upper)
      if observation.evaluation < 1 ||
        observation.evaluation > record.evaluations ||
        !observation.point.feasible ||
        !(record.best_value is Some(best) &&
        best <= observation.point.true_value) {
        raise BenchmarkError::InvalidInput("invalid best noisy observation")
      }
    }
  } else if record.noise_stream_seed is Some(_) ||
    record.noise_draws != 0 ||
    record.observed_best is Some(_) ||
    record.recommendation is Some(_) ||
    record.validation_evaluations != 0 {
    raise BenchmarkError::InvalidInput("noise diagnostics without noise")
  }
}
