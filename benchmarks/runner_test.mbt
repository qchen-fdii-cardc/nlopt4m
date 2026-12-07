///|
test "benchmark runs are reproducible and obey strict budgets" {
  for
    algorithm in [
      @benchmarks.Bfgs,
      @benchmarks.Lbfgs,
      @benchmarks.DifferentialEvolution,
      @benchmarks.ParticleSwarm,
      @benchmarks.PatternSearch,
      @benchmarks.NelderMead,
    ] {
    let a = @benchmarks.run(Sphere, algorithm, 42UL, dimension=2)
    let b = @benchmarks.run(Sphere, algorithm, 42UL, dimension=2)
    assert_true(a.evaluations <= a.budget)
    assert_true(a.hit_evaluation is Some(_))
    assert_eq(a.evaluations, b.evaluations)
    assert_eq(a.hit_evaluation, b.hit_evaluation)
    assert_eq(a.best_value, b.best_value)
    assert_true(a.error is None)
    for i in 1..<a.history.length() {
      assert_true(a.history[i].evaluation > a.history[i - 1].evaluation)
      assert_true(a.history[i].best_value < a.history[i - 1].best_value)
    }
  }
}

///|
test "population benchmark traces match upstream seeded runs" {
  let de = @benchmarks.run(
    Sphere,
    DifferentialEvolution,
    42UL,
    dimension=2,
    budget_per_dimension=30,
  )
  let pso = @benchmarks.run(
    Sphere,
    ParticleSwarm,
    42UL,
    dimension=2,
    budget_per_dimension=30,
  )
  assert_eq(de.evaluations, 60)
  assert_eq(pso.evaluations, 60)
  assert_eq(de.history.map(entry => entry.evaluation), [1, 2, 27, 38, 46, 56])
  assert_eq(pso.history.map(entry => entry.evaluation), [1, 2, 27, 38, 45, 55])
  assert_true((de.best_value.unwrap() - 0.26118823250046513).abs() < 1.0e-12)
  assert_true((pso.best_value.unwrap() - 0.636597970506132).abs() < 1.0e-12)
}

///|
test "native reference initialization uses the Rust ChaCha8 stream" {
  let reference = @benchmarks.run(
    Sphere,
    Lbfgs,
    0UL,
    dimension=2,
    budget_per_dimension=30,
    reference_start=true,
  )
  let ordinary = @benchmarks.run(
    Sphere,
    Lbfgs,
    0UL,
    dimension=2,
    budget_per_dimension=30,
  )
  assert_eq(reference.initialization, "reference-chacha8")
  assert_true(
    (reference.history[0].best_value - 4.4873858347495865).abs() < 1.0e-12,
  )
  assert_true(reference.history[0].best_value != ordinary.history[0].best_value)
  try @benchmarks.summarize([reference, ordinary]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incompatible initializations to be rejected")
  }
}

///|
test "exported starts match the runner's first local evaluation" {
  for reference_start in [false, true] {
    let start = @benchmarks.benchmark_start(
      Sphere,
      42UL,
      dimension=2,
      reference_start~,
    )
    let run = @benchmarks.run(
      Sphere,
      Lbfgs,
      42UL,
      dimension=2,
      reference_start~,
    )
    let initial_value = start[0] * start[0] + start[1] * start[1]
    assert_eq(run.history[0].best_value, initial_value)
    assert_eq(
      start,
      @benchmarks.benchmark_start(Sphere, 42UL, dimension=2, reference_start~),
    )
  }
  assert_eq(@benchmarks.benchmark_start(Booth, 0UL, dimension=4).length(), 2)
  try @benchmarks.benchmark_start(Ellipsoid, 0UL, dimension=1) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid dimension to be rejected")
  }
}

///|
test "external-pattern uses the deterministic midpoint and strict budget" {
  let a = @benchmarks.run(Booth, ExternalPattern, 0UL, budget_per_dimension=100)
  let b = @benchmarks.run(Booth, ExternalPattern, 9UL, budget_per_dimension=100)
  assert_true(a.error is None)
  assert_true(b.error is None)
  assert_eq(a.initialization, "midpoint")
  assert_eq(a.derivative_mode, "value-only")
  assert_eq(a.best_x, b.best_x)
  assert_eq(a.best_value, b.best_value)
  assert_eq(a.evaluations, b.evaluations)
  assert_eq(a.hit_evaluation, b.hit_evaluation)
  assert_eq(a.evaluations, 103)
  assert_eq(a.hit_evaluation, Some(103))
  assert_eq(a.best_x, Some([0.999755859375, 3.00048828125]))
  assert_eq(a.best_value, Some(5.364418029785156e-7))
  assert_eq(a.history.length(), b.history.length())
  for i in 0..<a.history.length() {
    assert_eq(a.history[i].evaluation, b.history[i].evaluation)
    assert_eq(a.history[i].best_value, b.history[i].best_value)
  }
  let limited = @benchmarks.run(
    Booth,
    ExternalPattern,
    0UL,
    budget_per_dimension=1,
  )
  assert_eq(limited.evaluations, 2)
  assert_eq(limited.termination, "MaxEvaluations")
}

///|
test "DIRECT benchmark uses the box center and preserves the budget" {
  let first = @benchmarks.run(
    Rosenbrock,
    Direct,
    0UL,
    dimension=2,
    budget_per_dimension=100,
  )
  let second = @benchmarks.run(
    Rosenbrock,
    Direct,
    9UL,
    dimension=2,
    budget_per_dimension=100,
    reference_start=true,
  )
  assert_true(first.error is None && second.error is None)
  assert_eq(first.initialization, "box-center")
  assert_eq(first.initialization, second.initialization)
  assert_eq(first.derivative_mode, "value-only")
  assert_eq(first.gradient_calls, 0)
  assert_eq(first.best_x, second.best_x)
  assert_eq(first.best_value, second.best_value)
  assert_eq(first.evaluations, second.evaluations)
  assert_true(first.evaluations <= first.budget)
  assert_true(first.best_value is Some(value) && value < 1.0)
}

///|
test "ERT charges failures and represents no successes as absent" {
  let a = @benchmarks.RunRecord::{
    problem: Sphere,
    algorithm: Bfgs,
    seed: 1UL,
    dimension: 2,
    budget: 100,
    evaluations: 20,
    gradient_calls: 20,
    derivative_mode: "analytic-forward-chain-rule",
    initialization: "benchmark-splitmix64",
    transformation: None,
    noise: None,
    noise_stream_seed: None,
    noise_draws: 0,
    observed_best: None,
    recommendation: None,
    validation_evaluations: 0,
    reference_value: 0.0,
    target_value: 1.0e-6,
    best_value: Some(0.0),
    best_x: Some([0.0, 0.0]),
    hit_evaluation: Some(10),
    hit_seconds: Some(0.1),
    seconds: 0.2,
    history: [],
    termination: "GradientTolerance",
    error: None,
  }
  let b = {
    ..a,
    seed: 2UL,
    evaluations: 100,
    hit_evaluation: None,
    hit_seconds: None,
    seconds: 1.0,
  }
  let summary = @benchmarks.summarize([a, b])
  assert_eq(summary.runs, 2)
  assert_eq(summary.successes, 1)
  assert_eq(summary.scored_recommendations, 0)
  assert_eq(summary.recommendation_successes, 0)
  assert_eq(summary.success_rate, 0.5)
  assert_eq(summary.ert_evaluations, Some(110.0))
  assert_true((summary.ert_seconds.unwrap() - 1.1).abs() < 1.0e-12)
  assert_true(@benchmarks.summarize([b]).ert_evaluations is None)
  let different_mode = {
    ..a,
    derivative_mode: "value-only",
    gradient_calls: 0,
  }
  let groups = @benchmarks.summarize_grouped([a, different_mode, b])
  assert_eq(groups.length(), 2)
  assert_eq(groups[0].summary.runs, 2)
  assert_eq(groups[0].summary.ert_evaluations, Some(110.0))
  assert_eq(groups[1].representative.derivative_mode, "value-only")
  assert_eq(groups[1].summary.runs, 1)
  let positive_zero = { ..a, target_value: 0.0, }
  let negative_zero = { ..a, target_value: -0.0, }
  assert_eq(
    @benchmarks.summarize_grouped([positive_zero, negative_zero]).length(),
    2,
  )
  let early_error = {
    ..b,
    evaluations: 0,
    error: Some("initialization failed"),
    termination: "Error",
    best_value: None,
    best_x: None,
  }
  let with_error = @benchmarks.summarize([a, early_error])
  assert_eq(with_error.errors, 1)
  assert_eq(with_error.ert_evaluations, Some(10.0))
  let incompatible = { ..b, budget: 101, }
  try @benchmarks.summarize([a, incompatible]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incomparable runs to be rejected")
  }
}

///|
test "benchmark records serialize as valid JSON" {
  let result = @benchmarks.run(Sphere, Bfgs, 42UL, dimension=2)
  let encoded = @json.ToJson::to_json(result).stringify()
  let decoded = @json.parse(encoded)
  assert_true(
    decoded
    is {
      "problem": String("Sphere"),
      "algorithm": String("Bfgs"),
      "seed": String("42"),
      "dimension": Number(2.0, ..),
      ..
    },
  )
}

///|
test "finite difference probes consume the strict evaluation budget" {
  let result = @benchmarks.run(
    Ackley,
    Bfgs,
    42UL,
    dimension=2,
    budget_per_dimension=1,
  )
  assert_eq(result.evaluations, 2)
  assert_eq(result.gradient_calls, 1)
  assert_eq(result.derivative_mode, "counted-central-difference")
  assert_eq(result.termination, "MaxEvaluations")
  assert_true(result.error is None)
}

///|
test "infeasible constrained points do not trigger solver target stops" {
  let result = @benchmarks.run(
    DiskLinear,
    DifferentialEvolution,
    42UL,
    budget_per_dimension=500,
  )
  assert_true(result.evaluations <= result.budget)
  assert_true(result.termination != "TargetReached")
}

///|
test "transformed runs record and validate their instance" {
  let instance = @benchmarks.transformation(
    Sphere,
    17UL,
    dimension=2,
    shift=true,
    rotate=true,
  ).unwrap()
  let result = @benchmarks.run(
    Sphere,
    Bfgs,
    42UL,
    dimension=2,
    transformation=instance,
  )
  assert_true(result.hit_evaluation is Some(_))
  assert_true(result.error is None)
  let saved = result.transformation.unwrap()
  assert_eq(saved, instance)
  instance.shift[0] += 1.0
  assert_true(saved.shift[0] != instance.shift[0])
  try
    @benchmarks.summarize([
      result,
      { ..result, transformation: Some(instance), },
    ])
  catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected different instances to be incomparable")
  }
  let reflection = { ..saved, rotation: [[-1.0, 0.0], [0.0, 1.0]], }
  try
    @benchmarks.run(Sphere, Bfgs, 0UL, dimension=2, transformation=reflection)
  catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected improper rotation to be rejected")
  }
}

///|
test "noisy runs count draws, retain latent targets, and score recommendations" {
  let noise = @benchmarks.NoiseOptions::{
    distribution: Uniform,
    standard_deviation: 0.01,
    seed: 17UL,
  }
  let a = @benchmarks.run(
    Sphere,
    DifferentialEvolution,
    42UL,
    dimension=1,
    budget_per_dimension=3000,
    noise~,
  )
  let b = @benchmarks.run(
    Sphere,
    DifferentialEvolution,
    42UL,
    dimension=1,
    budget_per_dimension=3000,
    noise~,
  )
  assert_eq(a.noise_draws, a.evaluations)
  assert_eq(a.best_value, b.best_value)
  assert_eq(a.hit_evaluation, b.hit_evaluation)
  assert_eq(a.noise_stream_seed, b.noise_stream_seed)
  assert_true(a.hit_evaluation is Some(hit) && a.evaluations > hit)
  assert_true(a.termination != "TargetReached")
  let observed = a.observed_best.unwrap()
  assert_true(observed.evaluation <= a.evaluations)
  assert_true(observed.point.feasible)
  assert_true(observed.point.observed_value != observed.point.true_value)
  let recommendation = a.recommendation.unwrap()
  assert_eq(a.validation_evaluations, 1)
  assert_true(recommendation.feasible)
  let successful = {
    ..a,
    recommendation: Some({
      ..recommendation,
      true_value: a.target_value,
      feasible: true,
    }),
  }
  let infeasible = {
    ..successful,
    recommendation: Some({
      ..recommendation,
      true_value: a.target_value,
      feasible: false,
    }),
  }
  let missing = { ..a, recommendation: None, }
  let summary = @benchmarks.summarize([successful, infeasible, missing])
  assert_eq(summary.scored_recommendations, 2)
  assert_eq(summary.recommendation_successes, 1)
  assert_true(
    (recommendation.true_value - recommendation.x[0] * recommendation.x[0]).abs() <
    1.0e-12,
  )
  let finite = @benchmarks.run(
    Ackley,
    Bfgs,
    42UL,
    dimension=2,
    budget_per_dimension=1,
    noise~,
  )
  assert_eq(finite.noise_draws, 2)
  assert_eq(finite.evaluations, 2)
  assert_eq(finite.derivative_mode, "counted-central-difference/noisy-values")
  assert_true(finite.recommendation is None)
  let recovered = @benchmarks.run(
    Ackley,
    Bfgs,
    42UL,
    dimension=2,
    budget_per_dimension=4,
    noise~,
  )
  assert_eq(recovered.evaluations, 8)
  assert_eq(recovered.termination, "MaxEvaluations")
  assert_true(recovered.error is None)
  assert_true(recovered.recommendation is Some(_))
  assert_eq(recovered.validation_evaluations, 1)
  let invalid = { ..noise, standard_deviation: 0.0, }
  try @benchmarks.run(Sphere, Bfgs, 0UL, noise=invalid) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid noise level")
  }
}
