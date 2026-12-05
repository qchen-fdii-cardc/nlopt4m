///|
test "upstream records preserve schema and full-width seeds" {
  let seed = 0xffffffffffffffffUL
  let instance = @benchmarks.transformation(
    Sphere,
    seed,
    dimension=2,
    shift=true,
  ).unwrap()
  let record = @benchmarks.run(
    Sphere,
    Bfgs,
    seed,
    dimension=2,
    transformation=instance,
  )
  let json = upstream_record(record)
  guard json is Object(fields) else { fail("expected record object") }
  let keys = [
    "schema_version", "problem", "group", "algorithm", "seed", "dimension", "budget",
    "evaluations", "gradient_calls", "derivative_mode", "reference_value", "target_value",
    "best_value", "best_x", "hit_evaluation", "hit_seconds", "seconds", "termination",
    "error", "history", "environment", "transformation", "noise", "noise_stream_seed",
    "noise_draws", "observed_best", "recommendation", "validation_evaluations",
  ]
  assert_eq(fields.length(), keys.length())
  for key in keys {
    assert_true(fields.contains(key))
  }
  assert_true(fields["problem"] is String("sphere"))
  assert_true(fields["algorithm"] is String("bfgs"))
  assert_true(fields["group"] is String("Smooth"))
  assert_true(fields["noise"] is Null)
  let text = json.stringify()
  assert_true(text.contains("\"seed\":18446744073709551615"))
  let row = csv_record(record, json)
  assert_true(row.has_prefix("sphere,bfgs,18446744073709551615,2,"))
  assert_true(row.contains("\"\"seed\"\":18446744073709551615"))
}

///|
test "upstream records encode noisy stream metadata" {
  let noise : @benchmarks.NoiseOptions = {
    distribution: Uniform,
    standard_deviation: 0.1,
    seed: 3UL,
  }
  let record = @benchmarks.run(Sphere, Bfgs, 0UL, dimension=2, noise~)
  let json = upstream_record(record)
  assert_true(
    json
    is {
      "noise": {
        "version": Number(1.0, ..),
        "distribution": String("uniform"),
        "seed": Number(3.0, ..),
        ..
      },
      "noise_stream_seed": Number(_, ..),
      ..
    },
  )
  assert_true(
    json.stringify().contains("\"noise_stream_seed\":12784255015488648728"),
  )
}

///|
test "upstream summaries include grouping and nullable ERT fields" {
  let record = @benchmarks.run(
    Sphere,
    Bfgs,
    0UL,
    dimension=2,
    budget_per_dimension=1,
  )
  let summary = @benchmarks.summarize([record])
  let json = upstream_summary(record, summary)
  guard json is Object(fields) else { fail("expected summary object") }
  let keys = [
    "problem", "algorithm", "dimension", "budget", "target_value", "environment",
    "transformation", "noise", "derivative_mode", "runs", "successes", "errors",
    "success_rate", "scored_recommendations", "recommendation_successes", "ert_evaluations",
    "ert_seconds",
  ]
  assert_eq(fields.length(), keys.length())
  for key in keys {
    assert_true(fields.contains(key))
  }
  assert_true(fields["problem"] is String("sphere"))
  assert_true(fields["ert_evaluations"] is Null)
  assert_true(fields["ert_seconds"] is Null)
}
