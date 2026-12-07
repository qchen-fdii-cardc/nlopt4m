///|
test "benchmark suite selection preserves smoke and exposes full catalog" {
  let smoke = select_problems(false)
  let full = select_problems(true)
  assert_eq(smoke.length(), 6)
  assert_eq(full, @benchmarks.catalog())
  assert_eq(full.length(), 35)
  assert_true(smoke.all(problem => full.contains(problem)))
}

///|
test "start records preserve the actual dimension and full seed" {
  let record = start_record(Booth, 18446744073709551615UL, 4, true)
  let text = record.stringify()
  assert_true(text.contains("\"problem\":\"booth\""))
  assert_true(text.contains("\"seed\":18446744073709551615"))
  assert_true(text.contains("\"dimension\":2"))
  assert_true(text.contains("\"initialization\":\"reference-chacha8\""))
}

///|
test "sphere records retain their start and raw local run" {
  let seed = 18446744073709551615UL
  let record = @benchmarks.run(
    Sphere,
    Lbfgs,
    seed,
    dimension=2,
    reference_start=true,
  )
  let json = comparison_record(record, true)
  guard json is Object(fields) else { fail("expected record object") }
  assert_true(fields["schema_version"] is Number(1.0, ..))
  assert_true(fields["implementation"] is String("nlopt4m"))
  assert_eq(fields["start"], start_record(Sphere, seed, 2, true))
  assert_eq(fields["run"], @json.to_json(record))
  let failed = comparison_record(
    { ..record, error: Some("example failure"), },
    true,
  )
  guard failed is Object(failed_fields) &&
    failed_fields["run"] is Object(failed_run) else {
    fail("expected failed run object")
  }
  assert_true(failed_run["error"] is String("example failure"))
}

///|
test "DIRECT comparison record uses its actual center" {
  let record = @benchmarks.run(Rosenbrock, Direct, 9UL, dimension=2)
  let json = comparison_record(record, true)
  guard json
    is {
      "start": { "initialization": String("box-center"), "x": Array(x), .. },
      ..
    } else {
    fail("expected box-center start")
  }
  assert_eq(x, [Json::number(0.0), Json::number(0.0)])
}

///|
test "sphere record selection is limited to the supported comparison" {
  validate_sphere_selection([Sphere], [Bfgs, Lbfgs, NelderMead])
  let cases : Array[
    (Array[@benchmarks.Problem], Array[@benchmarks.BenchmarkAlgorithm]),
  ] = [
    ([], [Lbfgs]),
    ([Rosenbrock], [Lbfgs]),
    ([Sphere, Rosenbrock], [Lbfgs]),
    ([Sphere], []),
    ([Sphere], [DifferentialEvolution]),
  ]
  for (problems, algorithms) in cases {
    try validate_sphere_selection(problems[:], algorithms[:]) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected invalid comparison selection")
    }
  }
}

///|
test "comparison records allow Rosenbrock without widening sphere records" {
  validate_arguments([
    "benchmarks", "--comparison-records", "--problem", "rosenbrock", "--algorithms",
    "lbfgs",
  ])
  validate_comparison_selection([Rosenbrock], [Lbfgs, NelderMead])
  validate_comparison_selection([Booth], [Lbfgs, Direct])
  try validate_sphere_selection([Rosenbrock], [Lbfgs]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("sphere-only mode must reject Rosenbrock")
  }
  try
    validate_arguments([
      "benchmarks", "--sphere-records", "--comparison-records",
    ])
  catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("record modes cannot be combined")
  }
}
