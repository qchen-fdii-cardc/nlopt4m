///|
priv struct PairSummary {
  problem : String
  family : String
  dimension : Int32
  budget : Int32
  initialization : String
  runtime_version : String
  target_value : Double
  mut runs : Int32
  mut local_hits : Int32
  mut reference_hits : Int32
  mut local_errors : Int32
  mut reference_errors : Int32
  mut both_hit : Int32
  mut local_only : Int32
  mut reference_only : Int32
  mut neither_hit : Int32
  mut local_evaluations : Double
  mut reference_evaluations : Double
  mut local_seconds : Double
  mut reference_seconds : Double
}

///|
fn ert(cost : Double, hits : Int32) -> Json {
  if hits == 0 {
    Json::null()
  } else {
    @json.to_json(cost / hits.to_double())
  }
}

///|
fn wilson_interval(hits : Int32, runs : Int32) -> Json {
  let n = runs.to_double()
  let p = hits.to_double() / n
  let z = 1.959963984540054
  let z2 = z * z
  let denominator = 1.0 + z2 / n
  let center = (p + z2 / (2.0 * n)) / denominator
  let half = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / denominator
  @json.to_json([
    (center - half).clamp(min=0.0, max=1.0),
    (center + half).clamp(min=0.0, max=1.0),
  ])
}

///|
fn summary_json(group : PairSummary, intervals : Bool) -> Json {
  let runs = group.runs.to_double()
  let result : Json = {
    "schema_version": @json.to_json(1),
    "problem": @json.to_json(group.problem),
    "family": @json.to_json(group.family),
    "dimension": @json.to_json(group.dimension),
    "budget": @json.to_json(group.budget),
    "initialization": @json.to_json(group.initialization),
    "reference_version": @json.to_json(group.runtime_version),
    "target_value": @json.to_json(group.target_value),
    "runs": @json.to_json(group.runs),
    "local_hits": @json.to_json(group.local_hits),
    "reference_hits": @json.to_json(group.reference_hits),
    "local_errors": @json.to_json(group.local_errors),
    "reference_errors": @json.to_json(group.reference_errors),
    "both_hit": @json.to_json(group.both_hit),
    "local_only": @json.to_json(group.local_only),
    "reference_only": @json.to_json(group.reference_only),
    "neither_hit": @json.to_json(group.neither_hit),
    "local_success_rate": @json.to_json(group.local_hits.to_double() / runs),
    "reference_success_rate": @json.to_json(
      group.reference_hits.to_double() / runs,
    ),
    "local_ert_evaluations": ert(group.local_evaluations, group.local_hits),
    "reference_ert_evaluations": ert(
      group.reference_evaluations,
      group.reference_hits,
    ),
    "local_ert_seconds": ert(group.local_seconds, group.local_hits),
    "reference_ert_seconds": ert(group.reference_seconds, group.reference_hits),
  }
  if intervals {
    guard result is Object(fields) else { abort("summary must be an object") }
    fields["schema_version"] = @json.to_json(2)
    fields["local_success_wilson_95"] = wilson_interval(
      group.local_hits,
      group.runs,
    )
    fields["reference_success_wilson_95"] = wilson_interval(
      group.reference_hits,
      group.runs,
    )
    fields["paired_hit_difference"] = @json.to_json(
      (group.local_only - group.reference_only).to_double() / runs,
    )
  }
  result
}

///|
fn accumulate_summary(
  group : PairSummary,
  outcome : TargetOutcome,
  local_error : Bool,
  reference_error : Bool,
) -> Unit raise {
  group.runs += 1
  if outcome.local_hit {
    group.local_hits += 1
  }
  if outcome.reference_hit {
    group.reference_hits += 1
  }
  if local_error {
    group.local_errors += 1
  }
  if reference_error {
    group.reference_errors += 1
  }
  match (outcome.local_hit, outcome.reference_hit) {
    (true, true) => group.both_hit += 1
    (true, false) => group.local_only += 1
    (false, true) => group.reference_only += 1
    (false, false) => group.neither_hit += 1
  }
  group.local_evaluations += outcome.local_cost_evaluations.to_double()
  group.reference_evaluations += outcome.reference_cost_evaluations.to_double()
  group.local_seconds += outcome.local_cost_seconds
  group.reference_seconds += outcome.reference_cost_seconds
  if !group.local_seconds.is_finite() || !group.reference_seconds.is_finite() {
    invalid("paired summary time overflow")
  }
}

///|
fn summarize_pairs(
  pairs : ArrayView[Json],
  all_targets~ : Bool = false,
  intervals~ : Bool = false,
) -> Array[Json] raise {
  let groups : Array[PairSummary] = []
  let indices : Map[
    (String, String, Int32, Int32, String, String, Double),
    Int32,
  ] = Map([])
  for pair in pairs {
    guard pair is Object(fields) &&
      fields.get("local") is Some(local_json) &&
      fields.get("reference") is Some(reference_json) &&
      fields.get("family") is Some(String(family)) &&
      fields.get("targets") is Some(Array(targets)) else {
      raise @benchmarks.BenchmarkError::InvalidInput("invalid paired record")
    }
    let local_input = decode_local(local_json)
    let reference = decode_reference(reference_json)
    let run = local_input.run
    if all_targets && reference.schema_version != 3 {
      invalid("all-target summary requires version 3 reference records")
    }
    for target in targets {
      let outcome : TargetOutcome = @json.from_json(target)
      if !all_targets && outcome.target_value != 1.0e-6 {
        continue
      }
      let key = (
        local_input.start.problem,
        family,
        run.dimension,
        run.budget,
        run.initialization,
        reference.runtime_version,
        outcome.target_value,
      )
      let group_index = match indices.get(key) {
        Some(index) => index
        None => {
          let index = groups.length()
          indices[key] = index
          groups.push({
            problem: local_input.start.problem,
            family,
            dimension: run.dimension,
            budget: run.budget,
            initialization: run.initialization,
            runtime_version: reference.runtime_version,
            target_value: outcome.target_value,
            runs: 0,
            local_hits: 0,
            reference_hits: 0,
            local_errors: 0,
            reference_errors: 0,
            both_hit: 0,
            local_only: 0,
            reference_only: 0,
            neither_hit: 0,
            local_evaluations: 0.0,
            reference_evaluations: 0.0,
            local_seconds: 0.0,
            reference_seconds: 0.0,
          })
          index
        }
      }
      accumulate_summary(
        groups[group_index],
        outcome,
        run.error is Some(_),
        reference.result < 0,
      )
    }
  }
  groups.map(group => summary_json(group, intervals))
}
