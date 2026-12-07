///|
test "versioned target records distinguish overshoot at every threshold" {
  let (local_input, reference) = fixture()
  guard reference is Object(fields) else { fail("expected reference object") }
  fields["schema_version"] = @json.to_json(3)
  fields["target_hits"] = [
    { "target_value": 0.01, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.0001, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.000001, "evaluation": 3, "seconds": 1.5 },
  ]
  let result = compare_pair(local_input, reference)
  guard result is Object(pair) && pair["targets"] is Array(targets) else {
    fail("expected target records")
  }

  assert_eq(targets.length(), 3)
  for target in targets {
    guard target is Object(record) else { fail("expected target object") }
    assert_eq(record["reference_hit"], @json.to_json(false))
    assert_true(record["reference_hit_evaluation"] is Number(3.0, ..))
    assert_true(record["reference_cost_evaluations"] is Number(2.0, ..))
  }
  fields["target_hits"] = [
    { "target_value": 0.000001, "evaluation": 3, "seconds": 1.5 },
  ]
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected missing looser target hits to fail")
  }
}

///|
test "reject inconsistent target histories" {
  let (local_input, reference) = fixture()
  guard local_input is Object(local_fields) &&
    local_fields["run"] is Object(run) &&
    run["history"] is Array(history) &&
    reference is Object(fields) else {
    fail("invalid fixture")
  }
  history.push({ "evaluation": 2, "seconds": 0.9, "best_value": 0.0 })
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inconsistent local best to fail")
  }
  ignore(history.pop())
  fields["schema_version"] = @json.to_json(3)
  fields["target_hits"] = [
    { "target_value": 0.01, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.01, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.0001, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.000001, "evaluation": 3, "seconds": 1.5 },
  ]
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected duplicate target to fail")
  }
}
