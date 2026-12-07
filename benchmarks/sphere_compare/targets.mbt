///|
fn target_results(
  run : LocalRunInput,
  reference : ReferenceInput,
  initial_value : Double,
) -> Array[Json] raise {
  let mut previous : LocalHistory? = None
  for item in run.history {
    if item.evaluation < 1 ||
      item.evaluation > run.evaluations ||
      !item.seconds.is_finite() ||
      item.seconds < 0.0 ||
      item.seconds > run.seconds ||
      !item.best_value.is_finite() ||
      item.best_value < 0.0 ||
      (
        previous is Some(p) &&
        (
          item.evaluation <= p.evaluation ||
          item.seconds < p.seconds ||
          item.best_value >= p.best_value
        )
      ) ||
      (
        previous is None &&
        (item.evaluation != 1 || item.best_value != initial_value)
      ) {
      invalid("invalid local Sphere target history")
    }
    previous = Some(item)
  }
  if previous.map(item => item.best_value) != run.best_value {
    invalid("local target history disagrees with best value")
  }
  let targets = [0.01, 0.0001, 0.000001]
  let events : Array[ReferenceTarget?] = [None, None, None]
  match (reference.schema_version, reference.target_hits) {
    (2, None) =>
      match (reference.hit_evaluation, reference.hit_seconds) {
        (Some(evaluation), Some(seconds)) =>
          events[2] = Some({ target_value: targets[2], evaluation, seconds, })
        (None, None) => ()
        _ => invalid("invalid legacy reference target hit")
      }
    (3, Some(hits)) =>
      for hit in hits {
        let mut index = -1
        for i in 0..<targets.length() {
          if hit.target_value == targets[i] {
            index = i
          }
        }
        if index < 0 ||
          events[index] is Some(_) ||
          !valid_hit(
            Some(hit.evaluation),
            Some(hit.seconds),
            reference.evaluations,
            reference.seconds,
          ) {
          invalid("invalid NLopt target history")
        }
        events[index] = Some(hit)
      }
    _ => invalid("reference target history does not match schema")
  }
  if events[2].map(hit => hit.evaluation) != reference.hit_evaluation ||
    events[2].map(hit => hit.seconds) != reference.hit_seconds {
    invalid("reference strict target history disagrees with hit")
  }
  let first = if reference.schema_version == 2 { 2 } else { 0 }
  let output : Array[Json] = []
  for i in first..<targets.length() {
    let target = targets[i]
    let mut local_event : LocalHistory? = None
    for item in run.history {
      if item.best_value <= target {
        local_event = Some(item)
        break
      }
    }
    let event = events[i]
    let reference_hit = event is Some(hit) && hit.evaluation <= reference.budget
    if reference_hit !=
      (reference.best_within_budget is Some(best) && best <= target) ||
      (
        reference.evaluations > 0 &&
        (event is Some(hit) && hit.evaluation == 1) != (initial_value <= target)
      ) ||
      (
        reference_hit &&
        event is Some(hit) &&
        hit.seconds > reference.within_budget_seconds
      ) ||
      (
        !reference_hit &&
        event is Some(hit) &&
        hit.seconds < reference.within_budget_seconds
      ) {
      invalid("reference target history disagrees with within-budget score")
    }
    if i > first && event is Some(hit) {
      if !(events[i - 1] is Some(prior) &&
        prior.evaluation <= hit.evaluation &&
        prior.seconds <= hit.seconds &&
        (prior.evaluation != hit.evaluation || prior.seconds == hit.seconds)) {
        invalid("reference target hits are not ordered")
      }
    }
    if i == 2 &&
      (
        local_event.map(hit => hit.evaluation) != run.hit_evaluation ||
        local_event.map(hit => hit.seconds) != run.hit_seconds
      ) {
      invalid("local strict target history disagrees with hit")
    }
    let local_evaluations = match local_event {
      Some(hit) => hit.evaluation
      None => run.evaluations
    }
    let local_seconds = match local_event {
      Some(hit) => hit.seconds
      None => run.seconds
    }
    let reference_evaluations = match event {
      Some(hit) if reference_hit => hit.evaluation
      _ => reference.within_budget_evaluations
    }
    let reference_seconds = match event {
      Some(hit) if reference_hit => hit.seconds
      _ => reference.within_budget_seconds
    }
    output.push({
      "target_value": @json.to_json(target),
      "local_hit": @json.to_json(local_event is Some(_)),
      "reference_hit": @json.to_json(reference_hit),
      "local_hit_evaluation": match local_event {
        Some(hit) => @json.to_json(hit.evaluation)
        None => Json::null()
      },
      "reference_hit_evaluation": match event {
        Some(hit) => @json.to_json(hit.evaluation)
        None => Json::null()
      },
      "local_hit_seconds": match local_event {
        Some(hit) => @json.to_json(hit.seconds)
        None => Json::null()
      },
      "reference_hit_seconds": match event {
        Some(hit) => @json.to_json(hit.seconds)
        None => Json::null()
      },
      "local_cost_evaluations": @json.to_json(local_evaluations),
      "reference_cost_evaluations": @json.to_json(reference_evaluations),
      "local_cost_seconds": @json.to_json(local_seconds),
      "reference_cost_seconds": @json.to_json(reference_seconds),
    })
  }
  output
}
