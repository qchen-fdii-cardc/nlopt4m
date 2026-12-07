///|
test "Wilson intervals retain uncertainty for all-hit and no-hit samples" {
  guard wilson_interval(0, 2)
    is Array([Number(zero_lower, ..), Number(zero_upper, ..)]) &&
    wilson_interval(1, 2)
    is Array([Number(mid_lower, ..), Number(mid_upper, ..)]) &&
    wilson_interval(2, 2)
    is Array([Number(full_lower, ..), Number(full_upper, ..)]) else {
    fail("expected interval endpoints")
  }
  assert_true(zero_lower.abs() < 1.0e-12)
  assert_true((zero_upper - 0.6576197724933469).abs() < 1.0e-12)
  assert_true((mid_lower - 0.09453120573423074).abs() < 1.0e-12)
  assert_true((mid_upper - 0.9054687942657693).abs() < 1.0e-12)
  assert_true((full_lower - 0.3423802275066531).abs() < 1.0e-12)
  assert_true((full_upper - 1.0).abs() < 1.0e-12)
}

///|
test "interval summaries preserve the original summary mode" {
  let (local_input, reference) = fixture()
  let pair = compare_pair(local_input, reference)
  let plain = summarize_pairs([pair])
  let enriched = summarize_pairs([pair], intervals=true)
  guard plain[0] is Object(original) && enriched[0] is Object(with_intervals) else {
    fail("expected summary objects")
  }
  assert_true(original["schema_version"] is Number(1.0, ..))
  assert_true(original.get("local_success_wilson_95") is None)
  assert_true(with_intervals["schema_version"] is Number(2.0, ..))
  assert_true(with_intervals["paired_hit_difference"] is Number(0.0, ..))
  assert_true(with_intervals["local_success_wilson_95"] is Array(_))
  assert_true(with_intervals["reference_success_wilson_95"] is Array(_))
  assert_true(with_intervals["local_ert_evaluations"] is Null)
}

///|
test "paired hit difference uses discordant outcomes" {
  let (local_input, reference) = fixture()
  guard local_input is Object(local_fields) &&
    local_fields["run"] is Object(run) &&
    run["history"] is Array(history) else {
    fail("invalid fixture")
  }
  run["best_x"] = @json.to_json([0.0, 0.0])
  run["best_value"] = @json.to_json(0.0)
  run["hit_evaluation"] = @json.to_json(2)
  run["hit_seconds"] = @json.to_json(0.9)
  history.push({ "evaluation": 2, "seconds": 0.9, "best_value": 0.0 })
  let pair = compare_pair(local_input, reference)
  let result = summarize_pairs([pair], intervals=true)
  assert_true(result[0] is { "paired_hit_difference": Number(1.0, ..), .. })
}
