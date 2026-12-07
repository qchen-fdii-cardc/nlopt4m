///|
test "noise command line validates distribution and level" {
  assert_true(noise_options([]) is None)
  let noise = noise_options([
    "--noise", "gaussian", "--noise-level", "0.5", "--noise-seed", "17",
  ]).unwrap()
  assert_true(noise.distribution is Gaussian)
  assert_eq(noise.standard_deviation, 0.5)
  assert_eq(noise.seed, 17UL)
  for
    args in [
      ["--noise", "gaussian"],
      ["--noise", "unknown", "--noise-level", "1"],
      ["--noise-level", "1"],
      ["--noise", "uniform", "--noise-level", "-1"],
      ["--noise", "laplace", "--noise-level"],
      ["--noise", "uniform", "--noise", "uniform", "--noise-level", "1"],
    ] {
    try noise_options(args[:]) catch {
      _ => ()
    } noraise {
      _ => fail("expected invalid noise arguments")
    }
  }
}

///|
test "NLopt catalog mode rejects additional options" {
  validate_arguments(["benchmarks", "--nlopt-catalog"])
  for
    args in [
      ["benchmarks", "--nlopt-catalog", "--summary"],
      ["benchmarks", "--nlopt-catalog", "--nlopt-catalog"],
      ["benchmarks", "--nlopt-catalog", "--problem", "sphere"],
    ] {
    try validate_arguments(args[:]) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected incompatible options to be rejected")
    }
  }
}

///|
test "start export accepts only relevant options" {
  validate_arguments([
    "benchmarks", "--starts", "--problem", "sphere", "--seeds", "0..3", "--dimension",
    "2", "--reference-start",
  ])
  for
    args in [
      ["benchmarks", "--starts", "--summary"],
      ["benchmarks", "--starts", "--starts"],
      ["benchmarks", "--starts", "--noise", "gaussian"],
      ["benchmarks", "--starts", "--nlopt-catalog"],
    ] {
    try validate_arguments(args[:]) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected incompatible options to be rejected")
    }
  }
}

///|
test "sphere records reject incompatible output and instance options" {
  validate_arguments([
    "benchmarks", "--sphere-records", "--problem", "sphere", "--algorithms", "lbfgs,nelder-mead",
    "--seeds", "0..3", "--dimension", "2", "--budget-per-dimension", "1000", "--reference-start",
  ])
  for
    args in [
      ["benchmarks", "--sphere-records", "--summary"],
      ["benchmarks", "--sphere-records", "--sphere-records"],
      ["benchmarks", "--sphere-records", "--noise", "gaussian"],
      ["benchmarks", "--sphere-records", "--shift"],
      ["benchmarks", "--sphere-records", "--starts"],
    ] {
    try validate_arguments(args[:]) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected incompatible options to be rejected")
    }
  }
}
