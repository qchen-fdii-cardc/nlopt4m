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
  let imported = @benchmarks.read_upstream_jsonl(text[:]) catch {
    error => fail("import failed: \{Repr(error)}")
  }
  assert_eq(imported.length(), 1)
  assert_eq(imported[0].record.seed, seed)
  assert_eq(imported[0].record.transformation.unwrap().seed, seed)
  assert_eq(imported[0].record.initialization, "upstream-unspecified")
  assert_eq(imported[0].schema_version, 3)
  let summary = @benchmarks.summarize_imported(imported[:])[0].to_upstream_json()
  assert_true(summary.stringify().contains("\"seed\":18446744073709551615"))
  let row = csv_record(record, json)
  assert_true(row.has_prefix("sphere,bfgs,18446744073709551615,2,"))
  assert_true(row.contains("\"\"seed\"\":18446744073709551615"))
  let csv = csv_header + "\n" + row + "\n"
  let csv_imported = @benchmarks.read_upstream_csv(csv[:])
  assert_eq(csv_imported[0].record.seed, seed)
  let corrupted = csv_header + "\n" + "wrong" + row[6:].to_owned() + "\n"
  try @benchmarks.read_upstream_csv(corrupted[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(message) =>
      assert_true(message.contains("line 2"))
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inconsistent CSV columns")
  }
  guard fields["environment"] is Object(environment) &&
    fields["history"] is Array(history) &&
    history[0] is Object(entry) else {
    fail("expected environment and history")
  }
  environment["extra"] = Json::boolean(true)
  entry["extra"] = Json::boolean(true)
  let extended = json.stringify()
  assert_eq(@benchmarks.read_upstream_jsonl(extended[:]).length(), 1)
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
  let text = json.stringify()
  let imported = @benchmarks.read_upstream_jsonl(text[:]) catch {
    error => fail("import failed: \{Repr(error)}")
  }
  assert_eq(imported[0].record.noise_stream_seed, record.noise_stream_seed)
  assert_eq(
    imported[0].record.recommendation.unwrap().x,
    record.recommendation.unwrap().x,
  )
  guard json is Object(fields) else { fail("expected record") }
  fields["noise_stream_seed"] = Json::number(1.0)
  let corrupted = json.stringify()
  try @benchmarks.read_upstream_jsonl(corrupted[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid noise stream rejection")
  }
}

///|
test "upstream-shaped records round trip DIRECT" {
  let record = @benchmarks.run(Rosenbrock, Direct, 0UL, dimension=2)
  let text = upstream_record(record).stringify()
  let imported = @benchmarks.read_upstream_jsonl(text[:])
  assert_eq(imported.length(), 1)
  assert_true(imported[0].record.algorithm is Direct)
  assert_eq(imported[0].record.best_value, record.best_value)
}

///|
test "upstream reader rejects corrupted or incompatible records" {
  let record = @benchmarks.run(Booth, ExternalPattern, 0UL, dimension=2)
  let json = upstream_record(record)
  guard json is Object(fields) else { fail("expected record object") }
  fields["noise_draws"] = Json::number(1.0)
  let text = json.stringify()
  try @benchmarks.read_upstream_jsonl(text[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(message) =>
      assert_true(message.contains("line 1"))
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid noise accounting")
  }
  fields["noise_draws"] = Json::number(0.0)
  fields["unexpected"] = Json::boolean(true)
  let text = json.stringify()
  try @benchmarks.read_upstream_jsonl(text[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unknown field rejection")
  }
  fields.remove("unexpected")
  fields["dimension"] = Json::number(2.0, repr="2.0")
  let text = json.stringify()
  try @benchmarks.read_upstream_jsonl(text[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected non-integer dimension rejection")
  }
  try @benchmarks.read_upstream_jsonl("{}\n\n") catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected malformed input rejection")
  }
}

///|
test "imported summaries keep environments separate" {
  let record = @benchmarks.run(Booth, ExternalPattern, 0UL, dimension=2)
  let first = upstream_record(record)
  let second = upstream_record(record)
  guard second is Object(fields) && fields["environment"] is Object(environment) else {
    fail("expected environment")
  }
  environment["architecture"] = Json::string("different")
  let text = first.stringify() + "\n" + second.stringify() + "\n"
  let imported = @benchmarks.read_upstream_jsonl(text[:])
  let groups = @benchmarks.summarize_imported(imported[:])
  assert_eq(groups.length(), 2)
  assert_eq(groups[0].summary.runs, 1)
  assert_eq(groups[1].representative.environment.architecture, "different")
}

///|
test "upstream reader supports legacy records and rejects invalid history" {
  let record = @benchmarks.run(Booth, ExternalPattern, 0UL, dimension=2)
  let json = upstream_record(record)
  guard json is Object(fields) &&
    fields["history"] is Array(history) &&
    history[0] is Object(entry) else {
    fail("expected record and history")
  }
  fields["schema_version"] = Json::number(1.0)
  for
    key in [
      "transformation", "noise", "noise_stream_seed", "noise_draws", "observed_best",
      "recommendation", "validation_evaluations",
    ] {
    fields.remove(key)
  }
  let legacy = json.stringify()
  let imported = @benchmarks.read_upstream_jsonl(legacy[:])
  assert_eq(imported[0].schema_version, 1)
  assert_eq(imported[0].record.noise_draws, 0)
  fields["schema_version"] = Json::number(2.0)
  let version_two = json.stringify()
  assert_eq(
    @benchmarks.read_upstream_jsonl(version_two[:])[0].schema_version,
    2,
  )
  entry["evaluation"] = Json::number(0.0)
  let invalid = json.stringify()
  try @benchmarks.read_upstream_jsonl(invalid[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid history rejection")
  }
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
  let successful = @benchmarks.run(
    Sphere,
    Bfgs,
    0UL,
    dimension=2,
    budget_per_dimension=30,
  )
  let successful_json = upstream_summary(
    successful,
    @benchmarks.summarize([successful]),
  )
  assert_true(
    successful_json
    is {
      "successes": Number(1.0, ..),
      "ert_evaluations": Number(_, ..),
      "ert_seconds": Number(_, ..),
      ..
    },
  )
}
