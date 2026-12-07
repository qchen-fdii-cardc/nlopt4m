///|
fn fixture(seed~ : UInt64 = 0UL) -> (Json, Json) raise {
  let start = @benchmarks.benchmark_start(
    Sphere,
    seed,
    dimension=2,
    reference_start=true,
  )
  let numeric_seed = Json::number(seed.to_double(), repr=seed.to_string())
  let initial_value = start[0] * start[0] + start[1] * start[1]
  let local_input : Json = {
    "schema_version": 1,
    "implementation": "nlopt4m",
    "start": {
      "problem": "sphere",
      "seed": numeric_seed,
      "dimension": 2,
      "initialization": "reference-chacha8",
      "x": @json.to_json(start),
    },
    "run": {
      "problem": "Sphere",
      "algorithm": "Lbfgs",
      "seed": @json.to_json(seed.to_string()),
      "dimension": 2,
      "budget": 2,
      "evaluations": 2,
      "gradient_calls": 2,
      "derivative_mode": "analytic-forward-chain-rule",
      "initialization": "reference-chacha8",
      "reference_value": 0.0,
      "target_value": 0.000001,
      "best_value": @json.to_json(initial_value),
      "best_x": @json.to_json(start),
      "hit_evaluation": null,
      "hit_seconds": null,
      "seconds": 2.0,
      "termination": "MaxEvaluations",
      "error": null,
      "transformation": null,
      "noise": null,
      "noise_stream_seed": null,
      "noise_draws": 0,
      "validation_evaluations": 0,
      "observed_best": null,
      "recommendation": null,
      "history": [
        {
          "evaluation": 1,
          "seconds": 0.1,
          "best_value": @json.to_json(initial_value),
        },
      ],
    },
  }
  let reference : Json = {
    "schema_version": 2,
    "problem": "sphere",
    "algorithm": "NLOPT_LD_LBFGS",
    "runtime_version": "2.11.0",
    "seed": numeric_seed,
    "initialization": "reference-chacha8",
    "dimension": 2,
    "budget": 2,
    "target_value": 0.000001,
    "scoring_bounds": [-5.0, 5.0],
    "solver_bounds": null,
    "initial_step": null,
    "vector_storage": 10,
    "initial": @json.to_json(start),
    "phase": "optimize",
    "result": 2,
    "evaluations": 3,
    "nlopt_evaluations": 3,
    "gradient_calls": 3,
    "hit_evaluation": 3,
    "hit_seconds": 1.5,
    "hit_within_budget": false,
    "within_budget_evaluations": 2,
    "within_budget_seconds": 1.0,
    "best_within_budget": @json.to_json(initial_value),
    "best_x_within_budget": @json.to_json(start),
    "seconds": 2.0,
  }
  (local_input, reference)
}

///|
test "comparison preserves the raw records and excludes overshoot hits" {
  let (local_input, reference) = fixture()
  let compared = compare_pair(local_input, reference)
  guard compared is Object(fields) else { fail("expected comparison object") }
  assert_eq(fields["local_hit"], @json.to_json(false))
  assert_eq(fields["reference_hit"], @json.to_json(false))
  assert_true(fields["reference_cost_evaluations"] is Number(2.0, ..))
  assert_true(fields["reference_cost_seconds"] is Number(1.0, ..))
  assert_true(fields["local_cost_seconds"] is Number(2.0, ..))
  assert_eq(fields["local"], local_input)
  assert_eq(fields["reference"], reference)
  assert_eq(compare_records([local_input], [reference]).length(), 1)
}

///|
test "comparison rejects mismatched starts and inconsistent hit accounting" {
  let (local_input, reference) = fixture()
  guard reference is Object(fields) else { fail("expected reference object") }
  fields["initial"] = @json.to_json([1.0, 2.0])
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected mismatched points to fail")
  }
  let (local_input, reference) = fixture()
  guard reference is Object(fields) else { fail("expected reference object") }
  fields["hit_within_budget"] = @json.to_json(true)
  try compare_pair(local_input, reference) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inconsistent hit to fail")
  }
}

///|
test "comparison rejects missing and duplicate pairs" {
  let (local_input, reference) = fixture()
  for
    (locals, refs) in [
      ([local_input], []),
      ([local_input, local_input], [reference, reference]),
    ] {
    try compare_records(locals[:], refs[:]) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected invalid record set to fail")
    }
  }
}

///|
test "comparison preserves full width seeds and validates target scoring" {
  let (local_input, reference) = fixture(seed=18446744073709551615UL)
  let local_rows = parse_records([local_input.stringify()])
  let reference_rows = parse_records([reference.stringify()])
  let output = compare_pair(local_rows[0], reference_rows[0])
  guard output is Object(fields) else { fail("expected comparison object") }
  assert_eq(fields["seed"].stringify(), "18446744073709551615")
  assert_false(valid_best(Some(0.000001), Some([0.0010000002]), 1, Sphere, 5.0))
  assert_false(valid_best(Some(5.0), Some([6.0]), 1, Sphere, 5.0))
  try parse_records(["{\"seed\":1,\"seed\":2}"]) catch {
    _ => ()
  } noraise {
    _ => fail("expected duplicate JSON keys to fail")
  }
}
