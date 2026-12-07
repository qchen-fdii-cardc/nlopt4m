///|
test "Booth comparisons validate objective, bounds and fixed dimension" {
  let (local_input, reference) = rosenbrock_fixture()
  let start = @benchmarks.benchmark_start(
    Booth,
    0UL,
    dimension=2,
    reference_start=true,
  )
  let initial = comparison_value(Booth, start[:])
  guard local_input is Object(local_fields) &&
    local_fields["start"] is Object(start_fields) &&
    local_fields["run"] is Object(run) &&
    reference is Object(fields) else {
    fail("invalid fixture")
  }
  start_fields["problem"] = @json.to_json("booth")
  start_fields["x"] = @json.to_json(start)
  run["problem"] = @json.to_json("Booth")
  run["best_x"] = @json.to_json(start)
  run["best_value"] = @json.to_json(initial)
  run["history"] = [
    { "evaluation": 1, "seconds": 0.1, "best_value": @json.to_json(initial) },
  ]
  fields["problem"] = @json.to_json("booth")
  fields["initial"] = @json.to_json(start)
  fields["scoring_bounds"] = @json.to_json([-10.0, 10.0])
  fields["best_x_within_budget"] = @json.to_json(start)
  fields["best_within_budget"] = @json.to_json(initial)
  let pair = compare_pair(local_input, reference)
  let summaries = summarize_pairs([pair], all_targets=true)
  assert_eq(summaries.length(), 3)
  assert_true(summaries[0] is { "problem": String("booth"), .. })
  assert_false(valid_best(Some(0.0), Some([0.0, 0.0]), 2, Booth, 10.0))
  start_fields["dimension"] = @json.to_json(3)
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid Booth dimension")
  }
}
