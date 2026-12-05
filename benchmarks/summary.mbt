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
    if run.problem != first.problem ||
      run.algorithm != first.algorithm ||
      run.dimension != first.dimension ||
      run.budget != first.budget ||
      run.target_value != first.target_value ||
      run.derivative_mode != first.derivative_mode ||
      run.initialization != first.initialization ||
      run.transformation != first.transformation ||
      run.noise != first.noise ||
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
