///|
/// Expected running time in evaluations and seconds. Both ERT values are
/// absent if no run hit the target; failed runs contribute their total cost.
#derive(Debug, ToJson)
pub(all) struct Summary {
  runs : Int32
  successes : Int32
  errors : Int32
  success_rate : Double
  scored_recommendations : Int32
  recommendation_successes : Int32
  ert_evaluations : Double?
  ert_seconds : Double?
}

///|
/// A summary together with one run identifying its configuration.
#derive(Debug)
pub(all) struct SummaryGroup {
  representative : RunRecord
  summary : Summary
}

///|
fn same_float_array(a : ArrayView[Double], b : ArrayView[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i].reinterpret_as_uint64() != b[i].reinterpret_as_uint64() {
      return false
    }
  }
  true
}

///|
fn same_transformation(a : Transformation?, b : Transformation?) -> Bool {
  match (a, b) {
    (None, None) => true
    (Some(a), Some(b)) => {
      if a.version != b.version ||
        a.seed != b.seed ||
        a.shift_enabled != b.shift_enabled ||
        a.rotation_enabled != b.rotation_enabled ||
        !same_float_array(a.shift[:], b.shift[:]) ||
        a.rotation.length() != b.rotation.length() {
        return false
      }
      for i in 0..<a.rotation.length() {
        if !same_float_array(a.rotation[i][:], b.rotation[i][:]) {
          return false
        }
      }
      true
    }
    _ => false
  }
}

///|
fn same_noise(a : NoiseOptions?, b : NoiseOptions?) -> Bool {
  match (a, b) {
    (None, None) => true
    (Some(a), Some(b)) =>
      a.distribution == b.distribution &&
      a.seed == b.seed &&
      a.standard_deviation.reinterpret_as_uint64() ==
      b.standard_deviation.reinterpret_as_uint64()
    _ => false
  }
}

///|
fn comparable_runs(a : RunRecord, b : RunRecord) -> Bool {
  a.problem == b.problem &&
  a.algorithm == b.algorithm &&
  a.dimension == b.dimension &&
  a.budget == b.budget &&
  a.target_value.reinterpret_as_uint64() ==
  b.target_value.reinterpret_as_uint64() &&
  a.derivative_mode == b.derivative_mode &&
  a.initialization == b.initialization &&
  same_transformation(a.transformation, b.transformation) &&
  same_noise(a.noise, b.noise)
}

///|
/// Group runs by configuration and summarize each group in first-seen order.
/// Different initialization streams are kept separate even though the
/// upstream record schema does not record that distinction.
pub fn summarize_grouped(
  records : ArrayView[RunRecord],
) -> Array[SummaryGroup] raise BenchmarkError {
  let groups : Array[Array[RunRecord]] = []
  for run in records {
    let mut group_index = -1
    for i in 0..<groups.length() {
      if comparable_runs(groups[i][0], run) {
        group_index = i
        break
      }
    }
    if group_index < 0 {
      groups.push([run])
    } else {
      groups[group_index].push(run)
    }
  }
  let result : Array[SummaryGroup] = []
  for group in groups {
    result.push({ representative: group[0], summary: summarize(group[:]), })
  }
  result
}

///|
/// Summarize comparable runs of the same problem, algorithm and budget.
pub fn summarize(
  records : ArrayView[RunRecord],
) -> Summary raise BenchmarkError {
  if records.is_empty() {
    raise BenchmarkError::InvalidInput("cannot summarize an empty run set")
  }
  let first = records[0]
  let mut hits = 0
  let mut errors = 0
  let mut scored = 0
  let mut recommended_hits = 0
  let mut spent = 0.0
  let mut elapsed = 0.0
  for run in records {
    if !comparable_runs(run, first) ||
      run.dimension < 1 ||
      run.budget < 1 ||
      !run.target_value.is_finite() ||
      run.evaluations < 0 ||
      (run.evaluations == 0 && run.error is None) ||
      run.evaluations > run.budget ||
      !run.seconds.is_finite() ||
      run.seconds < 0.0 {
      raise BenchmarkError::InvalidInput("benchmark runs are not comparable")
    }
    if run.error is Some(_) {
      errors += 1
    }
    if run.recommendation is Some(point) {
      scored += 1
      if point.feasible && point.true_value <= run.target_value {
        recommended_hits += 1
      }
    }
    match (run.hit_evaluation, run.hit_seconds) {
      (Some(hit), Some(time)) => {
        if hit < 1 ||
          hit > run.evaluations ||
          !time.is_finite() ||
          time < 0.0 ||
          time > run.seconds {
          raise BenchmarkError::InvalidInput("invalid target-hit evaluation")
        }
        hits += 1
        spent += hit.to_double()
        elapsed += time
      }
      (None, None) => {
        spent += run.evaluations.to_double()
        elapsed += run.seconds
      }
      _ =>
        raise BenchmarkError::InvalidInput(
          "target-hit time and evaluation disagree",
        )
    }
  }
  {
    runs: records.length(),
    successes: hits,
    errors,
    success_rate: hits.to_double() / records.length().to_double(),
    scored_recommendations: scored,
    recommendation_successes: recommended_hits,
    ert_evaluations: if hits == 0 {
      None
    } else {
      Some(spent / hits.to_double())
    },
    ert_seconds: if hits == 0 {
      None
    } else {
      Some(elapsed / hits.to_double())
    },
  }
}
