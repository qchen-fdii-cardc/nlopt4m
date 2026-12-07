///|
test "pair BFGS with each NLopt variable-metric variant as a family comparison" {
  for algorithm in ["NLOPT_LD_VAR1", "NLOPT_LD_VAR2"] {
    let (local_input, reference) = fixture()
    guard local_input is Object(local_fields) &&
      local_fields["run"] is Object(run) &&
      reference is Object(fields) else {
      fail("invalid fixture")
    }
    run["algorithm"] = @json.to_json("Bfgs")
    fields["algorithm"] = @json.to_json(algorithm)
    fields["vector_storage"] = Json::null()
    let pairs = compare_records([local_input], [reference])
    guard pairs[0] is Object(pair) && pair["family"] is String(family) else {
      fail("expected paired record")
    }
    assert_eq(
      family,
      if algorithm == "NLOPT_LD_VAR1" {
        "bfgs-var1"
      } else {
        "bfgs-var2"
      },
    )
    fields["vector_storage"] = @json.to_json(10)
    try compare_pair(local_input, reference) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected mismatched settings to fail")
    }
  }
}
