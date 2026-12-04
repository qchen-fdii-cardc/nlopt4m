///|
fn select_problems(full_catalog : Bool) -> Array[@benchmarks.Problem] {
  if full_catalog {
    return @benchmarks.catalog()
  }
  [Sphere, Rosenbrock, Booth, Rastrigin, LinearFit, CoupledQp]
}

///|
fn main raise {
  let args = @env.args()
  let summary_only = args.contains("--summary")
  let problems = select_problems(args.contains("--catalog"))
  let shift = args.contains("--shift")
  let rotate = args.contains("--rotate")
  let noise = noise_options(args[:])
  let algorithms : Array[@benchmarks.BenchmarkAlgorithm] = [
    Bfgs,
    Lbfgs,
    DifferentialEvolution,
    ParticleSwarm,
    PatternSearch,
    NelderMead,
  ]
  for problem in problems {
    let instance = @benchmarks.transformation(problem, 0UL, shift~, rotate~)
    for algorithm in algorithms {
      let records = []
      for seed in [0UL, 1UL, 2UL] {
        let record = @benchmarks.run(
          problem,
          algorithm,
          seed,
          transformation?=instance,
          noise?,
        )
        records.push(record)
        if !summary_only {
          println(@json.ToJson::to_json(record).stringify())
        }
      }
      if summary_only {
        let summary = @benchmarks.summarize(records[:])
        let output : Json = {
          "problem": @json.ToJson::to_json(problem),
          "algorithm": @json.ToJson::to_json(algorithm),
          "dimension": @json.ToJson::to_json(records[0].dimension),
          "budget": @json.ToJson::to_json(records[0].budget),
          "transformation": @json.ToJson::to_json(instance),
          "noise": @json.ToJson::to_json(noise),
          "summary": @json.ToJson::to_json(summary),
        }
        println(output.stringify())
      }
    }
  }
}
