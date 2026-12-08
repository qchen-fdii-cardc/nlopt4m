///|
test "NLopt COBYLA comparison retains scores and reference" {
  let row = reference_fixture()
  guard row is Object(fields) else { fail("expected reference object") }
  fields["algorithm"] = @json.to_json("NLOPT_LN_COBYLA")
  fields["objective_gradients"] = @json.to_json(0)
  fields["inequality_gradients"] = @json.to_json(0)
  fields["equality_gradients"] = @json.to_json(0)
  let (paired, failed) = compare(row, nlopt_cobyla=true)
  assert_false(failed)
  guard paired
    is {
      "family": String("cobyla-nlopt-derived"),
      "reference": raw,
      "local": {
        "algorithm": String("nlopt_ln_cobyla"),
        "initial_step": Array([Number(1.0, ..), Number(1.0, ..)]),
        "evaluations": Number(100.0, ..),
        "hit_evaluation": Number(4.0, ..),
        "hit_within_budget": True,
        "reported_x": Array(_),
        "reported_value": Number(1.0625, ..),
        "error": Null,
        ..
      },
      ..
    } else {
    fail("expected NLopt-derived COBYLA comparison")
  }
  assert_eq(raw, row)
}

///|
test "NLopt COBYLA comparison rejects conflicting families" {
  try compare(reference_fixture(), cobyla=true, nlopt_cobyla=true) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected conflicting comparison families to be rejected")
  }
}
