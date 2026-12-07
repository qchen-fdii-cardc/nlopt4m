///|
test "benchmark selection supports suites, algorithms, and seed ranges" {
  let global = selected_problems(["--suite", "global"])
  assert_true(global.all(problem => problem.group() is Global))
  assert_true(global.contains(@benchmarks.Rastrigin))
  assert_eq(selected_problems(["--problem", "dixon-price"]), [
    @benchmarks.DixonPrice,
  ])
  assert_eq(selected_algorithms(["--algorithms", "lbfgs,de"]), [
    @benchmarks.Lbfgs,
    @benchmarks.DifferentialEvolution,
  ])
  assert_eq(selected_algorithms(["--algorithms", "external-pattern"]), [
    @benchmarks.ExternalPattern,
  ])
  assert_eq(selected_algorithms(["--algorithms", "direct"]), [
    @benchmarks.Direct,
  ])
  assert_eq(selected_seeds(["--seeds", "4..7"]), [4UL, 5UL, 6UL])
  assert_true(switch_value(["--shift", "on"], "--shift"))
  assert_false(switch_value(["--shift", "off"], "--shift"))
}

///|
test "benchmark argument validation rejects invalid options and selections" {
  for
    args in [
      ["--unknown"],
      ["--shift", "invalid"],
      ["--dimension"],
      ["--summary", "stray"],
    ] {
    try validate_arguments(args[:]) catch {
      @benchmarks.BenchmarkError::InvalidInput(_) => ()
      error => fail("unexpected error: \{Repr(error)}")
    } noraise {
      _ => fail("expected invalid arguments")
    }
  }
  try selected_algorithms(["--algorithms", "de,de"]) catch {
    _ => ()
  } noraise {
    _ => fail("expected duplicate algorithms to fail")
  }
  try selected_seeds(["--seeds", "0..10001"]) catch {
    _ => ()
  } noraise {
    _ => fail("expected oversized seed range to fail")
  }
}
