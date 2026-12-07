///|
test "comparison retains setup failures without objective evaluations" {
  let (local_input, reference) = fixture()
  guard local_input is Object(local_fields) &&
    local_fields["run"] is Object(run) &&
    reference is Object(reference_fields) else {
    fail("invalid fixture")
  }
  run["evaluations"] = @json.to_json(0)
  run["gradient_calls"] = @json.to_json(0)
  run["derivative_mode"] = @json.to_json("value-only")
  run["best_value"] = Json::null()
  run["best_x"] = Json::null()
  run["history"] = Json::array([])
  run["error"] = @json.to_json("setup failure")
  reference_fields["phase"] = @json.to_json("setup")
  reference_fields["result"] = @json.to_json(-2)
  reference_fields["evaluations"] = @json.to_json(0)
  reference_fields["nlopt_evaluations"] = @json.to_json(0)
  reference_fields["gradient_calls"] = @json.to_json(0)
  reference_fields["hit_evaluation"] = Json::null()
  reference_fields["hit_seconds"] = Json::null()
  reference_fields["hit_within_budget"] = @json.to_json(false)
  reference_fields["within_budget_evaluations"] = @json.to_json(0)
  reference_fields["best_within_budget"] = Json::null()
  reference_fields["best_x_within_budget"] = Json::null()
  let pair = compare_pair(local_input, reference)
  guard pair is Object(fields) else { fail("expected pair object") }
  assert_true(fields["local_error"] is String("setup failure"))
  assert_true(fields["reference_result"] is Number(-2.0, ..))
  let summary = summarize_pairs([pair])
  guard summary[0] is Object(group) else { fail("expected summary object") }
  assert_eq(group["local_errors"], @json.to_json(1))
  assert_eq(group["reference_errors"], @json.to_json(1))
  assert_true(group["local_ert_evaluations"] is Null)
  assert_true(group["reference_ert_evaluations"] is Null)
}
