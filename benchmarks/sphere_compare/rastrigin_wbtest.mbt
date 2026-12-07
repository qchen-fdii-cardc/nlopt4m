///|
test "Rastrigin paired targets use the multimodal objective" {
  let (local_input, reference) = fixture()
  let start = @benchmarks.benchmark_start(
    Rastrigin,
    0UL,
    dimension=2,
    reference_start=true,
  )
  let initial = comparison_value(Rastrigin, start[:])
  guard local_input is Object(local_fields) &&
    local_fields["start"] is Object(start_fields) &&
    local_fields["run"] is Object(run) &&
    reference is Object(fields) else {
    fail("invalid fixture")
  }
  start_fields["problem"] = @json.to_json("rastrigin")
  start_fields["x"] = @json.to_json(start)
  run["problem"] = @json.to_json("Rastrigin")
  run["best_x"] = @json.to_json([0.0, 0.0])
  run["best_value"] = @json.to_json(0.0)
  run["hit_evaluation"] = @json.to_json(2)
  run["hit_seconds"] = @json.to_json(0.9)
  run["history"] = [
    { "evaluation": 1, "seconds": 0.1, "best_value": @json.to_json(initial) },
    { "evaluation": 2, "seconds": 0.9, "best_value": 0.0 },
  ]
  fields["schema_version"] = @json.to_json(3)
  fields["problem"] = @json.to_json("rastrigin")
  fields["initial"] = @json.to_json(start)
  fields["scoring_bounds"] = @json.to_json([-5.12, 5.12])
  fields["best_x_within_budget"] = @json.to_json([0.0, 0.0])
  fields["best_within_budget"] = @json.to_json(0.0)
  fields["hit_evaluation"] = @json.to_json(2)
  fields["hit_seconds"] = @json.to_json(0.9)
  fields["hit_within_budget"] = @json.to_json(true)
  fields["target_hits"] = [
    { "target_value": 0.01, "evaluation": 2, "seconds": 0.9 },
    { "target_value": 0.0001, "evaluation": 2, "seconds": 0.9 },
    { "target_value": 0.000001, "evaluation": 2, "seconds": 0.9 },
  ]
  let pair = compare_pair(local_input, reference)
  let summaries = summarize_pairs([pair], all_targets=true)
  assert_eq(summaries.length(), 3)
  for summary in summaries {
    assert_true(
      summary
      is {
        "problem": String("rastrigin"),
        "local_hits": Number(1.0, ..),
        "reference_hits": Number(1.0, ..),
        ..
      },
    )
  }
  fields["best_x_within_budget"] = @json.to_json([1.0, 1.0])
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incorrect Rastrigin best to fail")
  }
}
