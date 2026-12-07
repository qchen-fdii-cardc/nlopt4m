///|
test "target summaries distinguish coarse hits from strict misses" {
  let (local_input, reference) = fixture()
  guard local_input is Object(local_fields) &&
    local_fields["run"] is Object(run) &&
    run["history"] is Array(history) &&
    reference is Object(reference_fields) else {
    fail("invalid fixture")
  }
  run["best_value"] = @json.to_json(0.0025)
  run["best_x"] = @json.to_json([0.05, 0.0])
  history.push({ "evaluation": 2, "seconds": 0.9, "best_value": 0.0025 })
  reference_fields["schema_version"] = @json.to_json(3)
  reference_fields["best_within_budget"] = @json.to_json(0.0025)
  reference_fields["best_x_within_budget"] = @json.to_json([0.05, 0.0])
  reference_fields["target_hits"] = [
    { "target_value": 0.01, "evaluation": 2, "seconds": 0.9 },
    { "target_value": 0.0001, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.000001, "evaluation": 3, "seconds": 1.5 },
  ]
  let pair = compare_pair(local_input, reference)
  let all = summarize_pairs([pair], all_targets=true)
  assert_eq(all.length(), 3)
  guard all[0] is Object(coarse) &&
    all[1] is Object(medium) &&
    all[2] is Object(strict) else {
    fail("expected target summaries")
  }
  assert_true(coarse["target_value"] is Number(0.01, ..))
  assert_true(coarse["local_hits"] is Number(1.0, ..))
  assert_true(coarse["reference_hits"] is Number(1.0, ..))
  assert_true(coarse["local_ert_evaluations"] is Number(2.0, ..))
  assert_true(medium["local_ert_evaluations"] is Null)
  assert_true(strict["reference_ert_evaluations"] is Null)
  assert_eq(summarize_pairs([pair]).length(), 1)
}

///|
test "old reference records cannot claim missing target results" {
  let (local_input, reference) = fixture()
  let pair = compare_pair(local_input, reference)
  try summarize_pairs([pair], all_targets=true) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected old records to lack multi-target data")
  }
}
