///|
fn rosenbrock_fixture() -> (Json, Json) raise {
  let (local_input, reference) = fixture()
  let start = @benchmarks.benchmark_start(
    Rosenbrock,
    0UL,
    dimension=2,
    reference_start=true,
  )
  let initial_value = comparison_value(Rosenbrock, start[:])
  guard local_input is Object(local_fields) &&
    local_fields["start"] is Object(start_fields) &&
    local_fields["run"] is Object(run) &&
    reference is Object(fields) else {
    fail("invalid fixture")
  }
  start_fields["problem"] = @json.to_json("rosenbrock")
  start_fields["x"] = @json.to_json(start)
  run["problem"] = @json.to_json("Rosenbrock")
  run["best_x"] = @json.to_json(start)
  run["best_value"] = @json.to_json(initial_value)
  run["history"] = [
    {
      "evaluation": 1,
      "seconds": 0.1,
      "best_value": @json.to_json(initial_value),
    },
  ]
  fields["schema_version"] = @json.to_json(3)
  fields["problem"] = @json.to_json("rosenbrock")
  fields["initial"] = @json.to_json(start)
  fields["scoring_bounds"] = @json.to_json([-3.0, 3.0])
  fields["best_x_within_budget"] = @json.to_json(start)
  fields["best_within_budget"] = @json.to_json(initial_value)
  fields["target_hits"] = [
    { "target_value": 0.01, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.0001, "evaluation": 3, "seconds": 1.5 },
    { "target_value": 0.000001, "evaluation": 3, "seconds": 1.5 },
  ]
  (local_input, reference)
}

///|
test "pair and summarize both benchmark problems independently" {
  let (sphere_local, sphere_reference) = fixture()
  let (rosen_local, rosen_reference) = rosenbrock_fixture()
  let pairs = compare_records([sphere_local, rosen_local], [
    rosen_reference, sphere_reference,
  ])
  let summaries = summarize_pairs(pairs[:])
  assert_eq(summaries.length(), 2)
  assert_true(summaries[0] is { "problem": String("sphere"), .. })
  assert_true(summaries[1] is { "problem": String("rosenbrock"), .. })
  guard rosen_reference is Object(fields) else { fail("invalid fixture") }
  fields["scoring_bounds"] = @json.to_json([-5.0, 5.0])
  try compare_pair(rosen_local, rosen_reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incorrect scoring bounds to fail")
  }
}

///|
test "DIRECT pairs only matching center and bounded settings" {
  let (local_input, reference) = rosenbrock_fixture()
  guard local_input is Object(local_fields) &&
    local_fields["start"] is Object(start) &&
    local_fields["run"] is Object(run) &&
    reference is Object(fields) else {
    fail("invalid fixture")
  }
  start["initialization"] = @json.to_json("box-center")
  start["x"] = @json.to_json([0.0, 0.0])
  run["algorithm"] = @json.to_json("Direct")
  run["initialization"] = @json.to_json("box-center")
  run["derivative_mode"] = @json.to_json("value-only")
  run["gradient_calls"] = @json.to_json(0)
  run["best_x"] = @json.to_json([0.0, 0.0])
  run["best_value"] = @json.to_json(1.0)
  run["history"] = [{ "evaluation": 1, "seconds": 0.1, "best_value": 1.0 }]
  fields["algorithm"] = @json.to_json("NLOPT_GN_DIRECT")
  fields["initialization"] = @json.to_json("box-center")
  fields["initial"] = @json.to_json([0.0, 0.0])
  fields["best_x_within_budget"] = @json.to_json([0.0, 0.0])
  fields["best_within_budget"] = @json.to_json(1.0)
  fields["vector_storage"] = Json::null()
  fields["gradient_calls"] = @json.to_json(0)
  fields["solver_bounds"] = @json.to_json([-3.0, 3.0])
  assert_eq(compare_records([local_input], [reference]).length(), 1)
  fields["solver_bounds"] = Json::null()
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected missing DIRECT bounds to fail")
  }
  fields["solver_bounds"] = @json.to_json([-3.0, 3.0])
  start["x"] = @json.to_json([1.0, 0.0])
  fields["initial"] = @json.to_json([1.0, 0.0])
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incorrect center to fail")
  }
}

///|
test "Rosenbrock bounded simplex uses the exact initialized step" {
  let (local_input, reference) = rosenbrock_fixture()
  guard local_input is Object(local_fields) &&
    local_fields["run"] is Object(run) &&
    reference is Object(fields) else {
    fail("invalid fixture")
  }
  run["algorithm"] = @json.to_json("NelderMead")
  run["derivative_mode"] = @json.to_json("value-only")
  run["gradient_calls"] = @json.to_json(0)
  fields["algorithm"] = @json.to_json("NLOPT_LN_NELDERMEAD")
  fields["vector_storage"] = Json::null()
  fields["gradient_calls"] = @json.to_json(0)
  fields["solver_bounds"] = @json.to_json([-3.0, 3.0])
  fields["initial_step"] = @json.to_json(0.1 * 6.0)
  ignore(compare_pair(local_input, reference))
  fields["initial_step"] = @json.to_json(0.6)
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incorrect step to fail")
  }
  assert_false(valid_best(Some(0.0), Some([1.0, 0.0]), 2, Rosenbrock, 3.0))
}
