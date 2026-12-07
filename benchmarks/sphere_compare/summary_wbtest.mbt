///|
test "paired summary retains failures and counts overshoot as a miss" {
  let (first_local, first_reference) = fixture()
  guard first_local is Object(first_fields) &&
    first_fields["run"] is Object(first_run) &&
    first_reference is Object(first_ref) else {
    fail("invalid fixture")
  }
  first_run["error"] = @json.to_json("local failure")
  first_ref["result"] = @json.to_json(-1)
  let first = compare_pair(first_local, first_reference)
  guard first is Object(first_pair) else { fail("expected pair object") }
  assert_true(first_pair["local_error"] is String("local failure"))
  let (second_local, second_reference) = fixture(seed=1UL)
  guard second_local is Object(second_fields) &&
    second_fields["run"] is Object(second_run) &&
    second_reference is Object(second_ref) else {
    fail("invalid fixture")
  }
  second_run["hit_evaluation"] = @json.to_json(2)
  second_run["hit_seconds"] = @json.to_json(0.9)
  second_run["best_value"] = @json.to_json(0.0)
  second_run["best_x"] = @json.to_json([0.0, 0.0])
  guard second_run["history"] is Array(history) else { fail("missing history") }
  history.push({ "evaluation": 2, "seconds": 0.9, "best_value": 0.0 })
  second_ref["evaluations"] = @json.to_json(2)
  second_ref["nlopt_evaluations"] = @json.to_json(2)
  second_ref["gradient_calls"] = @json.to_json(2)
  second_ref["hit_evaluation"] = @json.to_json(2)
  second_ref["hit_seconds"] = @json.to_json(0.8)
  second_ref["hit_within_budget"] = @json.to_json(true)
  second_ref["best_within_budget"] = @json.to_json(0.0)
  second_ref["best_x_within_budget"] = @json.to_json([0.0, 0.0])
  let second = compare_pair(second_local, second_reference)
  let groups = summarize_pairs([first, second])
  assert_eq(groups.length(), 1)
  guard groups[0] is Object(summary) else { fail("expected summary object") }
  assert_eq(summary["runs"], @json.to_json(2))
  assert_eq(summary["local_hits"], @json.to_json(1))
  assert_eq(summary["reference_hits"], @json.to_json(1))
  assert_eq(summary["local_errors"], @json.to_json(1))
  assert_eq(summary["reference_errors"], @json.to_json(1))
  assert_eq(summary["both_hit"], @json.to_json(1))
  assert_eq(summary["neither_hit"], @json.to_json(1))
  assert_true(summary["local_ert_evaluations"] is Number(4.0, ..))
  assert_true(summary["reference_ert_evaluations"] is Number(4.0, ..))
  assert_true(summary["local_ert_seconds"] is Number(2.9, ..))
  assert_true(summary["reference_ert_seconds"] is Number(1.8, ..))
}

///|
test "paired summary leaves ERT unavailable without hits" {
  let (local_input, reference) = fixture()
  let groups = summarize_pairs([compare_pair(local_input, reference)])
  guard groups[0] is Object(summary) else { fail("expected summary object") }
  assert_true(summary["local_ert_evaluations"] is Null)
  assert_true(summary["reference_ert_seconds"] is Null)
  assert_eq(summary["neither_hit"], @json.to_json(1))
}
