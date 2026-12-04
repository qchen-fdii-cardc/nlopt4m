///|
test "noise streams are shared across algorithms and isolated from instances" {
  let noise = @benchmarks.NoiseOptions::{
    distribution: Gaussian,
    standard_deviation: 0.1,
    seed: 9UL,
  }
  let a = @benchmarks.run(
    Sphere,
    Bfgs,
    4UL,
    dimension=1,
    budget_per_dimension=1,
    noise~,
  )
  let b = @benchmarks.run(
    Sphere,
    Lbfgs,
    4UL,
    dimension=1,
    budget_per_dimension=1,
    noise~,
  )
  assert_eq(a.noise_stream_seed, b.noise_stream_seed)
  assert_eq(
    a.observed_best.unwrap().point.observed_value,
    b.observed_best.unwrap().point.observed_value,
  )
  let instance = @benchmarks.transformation(
    Sphere,
    5UL,
    dimension=1,
    shift=true,
  ).unwrap()
  let shifted = @benchmarks.run(
    Sphere,
    Bfgs,
    4UL,
    dimension=1,
    budget_per_dimension=1,
    transformation=instance,
    noise~,
  )
  assert_eq(a.noise_stream_seed, shifted.noise_stream_seed)
  let other = @benchmarks.run(
    Sphere,
    Bfgs,
    5UL,
    dimension=1,
    budget_per_dimension=1,
    noise~,
  )
  assert_true(a.noise_stream_seed != other.noise_stream_seed)
  let different_noise = { ..noise, standard_deviation: 0.2, }
  let different = @benchmarks.run(
    Sphere,
    Bfgs,
    4UL,
    dimension=1,
    budget_per_dimension=1,
    noise=different_noise,
  )
  try @benchmarks.summarize([a, different]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incompatible noise configurations")
  }
}
