///|
fn select_problems(full_catalog : Bool) -> Array[@benchmarks.Problem] {
  if full_catalog {
    return @benchmarks.catalog()
  }
  [Sphere, Rosenbrock, Booth, Rastrigin, LinearFit, CoupledQp]
}

///|
fn start_record(
  problem : @benchmarks.Problem,
  seed : UInt64,
  dimension : Int32,
  reference_start : Bool,
) -> Json raise {
  let x = @benchmarks.benchmark_start(
    problem,
    seed,
    dimension~,
    reference_start~,
  )
  {
    "problem": @json.to_json(problem.id()),
    "seed": unsigned_number(seed),
    "dimension": @json.to_json(x.length()),
    "initialization": @json.to_json(
      if reference_start {
        "reference-chacha8"
      } else {
        "benchmark-splitmix64"
      },
    ),
    "x": @json.to_json(x),
  }
}

///|
fn comparison_record(
  record : @benchmarks.RunRecord,
  reference_start : Bool,
) -> Json raise {
  let start : Json = if record.algorithm is Direct {
    {
      "problem": @json.to_json(record.problem.id()),
      "seed": unsigned_number(record.seed),
      "dimension": @json.to_json(record.dimension),
      "initialization": "box-center",
      "x": @json.to_json(Array::make(record.dimension, 0.0)),
    }
  } else {
    start_record(record.problem, record.seed, record.dimension, reference_start)
  }
  {
    "schema_version": @json.to_json(1),
    "implementation": @json.to_json("nlopt4m"),
    "start": start,
    "run": @json.to_json(record),
  }
}

///|
fn validate_sphere_selection(
  problems : ArrayView[@benchmarks.Problem],
  algorithms : ArrayView[@benchmarks.BenchmarkAlgorithm],
) -> Unit raise @benchmarks.BenchmarkError {
  if problems.length() != 1 ||
    !(problems[0] is Sphere) ||
    algorithms.is_empty() ||
    !algorithms.all(algorithm => {
      algorithm is Bfgs ||
      algorithm is Lbfgs ||
      algorithm is NelderMead ||
      algorithm is Direct
    }) {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "--sphere-records requires --problem sphere and only bfgs,lbfgs,nelder-mead,direct algorithms",
    )
  }
}

///|
fn validate_comparison_selection(
  problems : ArrayView[@benchmarks.Problem],
  algorithms : ArrayView[@benchmarks.BenchmarkAlgorithm],
) -> Unit raise @benchmarks.BenchmarkError {
  if problems.length() != 1 ||
    !(problems[0] is Sphere ||
    problems[0] is Rosenbrock ||
    problems[0] is Rastrigin ||
    problems[0] is Booth) ||
    algorithms.is_empty() ||
    !algorithms.all(algorithm => {
      algorithm is Bfgs ||
      algorithm is Lbfgs ||
      algorithm is NelderMead ||
      algorithm is Direct
    }) {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "--comparison-records requires sphere, rosenbrock, rastrigin or booth and bfgs,lbfgs,nelder-mead,direct",
    )
  }
}

///|
fn main raise {
  let args = @env.args()
  validate_arguments(args[:])
  if args.contains("--nlopt-catalog") {
    for algorithm in @benchmarks.nlopt_catalog() {
      println(@json.to_json(algorithm).stringify())
    }
    return
  }
  let summary_only = args.contains("--summary")
  let csv = args.contains("--csv")
  let upstream = args.contains("--upstream-records")
  let reference_start = args.contains("--reference-start")
  if csv && summary_only {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "--csv cannot be combined with --summary",
    )
  }
  let problems = selected_problems(args[:])
  let shift = switch_value(args[:], "--shift")
  let rotate = switch_value(args[:], "--rotate")
  let noise = noise_options(args[:])
  let algorithms = selected_algorithms(args[:])
  let seeds = selected_seeds(args[:])
  let dimension = match option_value(args[:], "--dimension") {
    Some(text) => @string.parse_int(text[:])
    None => 4
  }
  let budget = match option_value(args[:], "--budget-per-dimension") {
    Some(text) => @string.parse_int(text[:])
    None => 1000
  }
  let instance_seed = match option_value(args[:], "--instance-seed") {
    Some(text) => @string.parse_uint64(text[:])
    None => 0UL
  }
  if dimension < 1 || dimension > 128 || budget < 1 {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "invalid dimension or evaluation budget",
    )
  }
  let sphere_records = args.contains("--sphere-records")
  let comparison_records = args.contains("--comparison-records")
  if sphere_records {
    validate_sphere_selection(problems[:], algorithms[:])
  }
  if comparison_records {
    validate_comparison_selection(problems[:], algorithms[:])
    if problems[0] is Booth && dimension != 2 {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "Booth comparisons require dimension 2",
      )
    }
  }
  if args.contains("--starts") {
    for problem in problems {
      for seed in seeds {
        println(
          start_record(problem, seed, dimension, reference_start).stringify(),
        )
      }
    }
    return
  }
  if csv {
    println(csv_header)
  }
  let mut errors = 0
  for problem in problems {
    let instance = @benchmarks.transformation(
      problem,
      instance_seed,
      dimension~,
      shift~,
      rotate~,
    )
    for algorithm in algorithms {
      let records = []
      for seed in seeds {
        let record = @benchmarks.run(
          problem,
          algorithm,
          seed,
          dimension~,
          budget_per_dimension=budget,
          transformation?=instance,
          noise?,
          reference_start~,
        )
        if record.error is Some(_) {
          errors += 1
        }
        records.push(record)
        if !summary_only {
          let json = if sphere_records || comparison_records {
            comparison_record(record, reference_start)
          } else if upstream {
            upstream_record(record)
          } else {
            @json.to_json(record)
          }
          if csv {
            println(csv_record(record, json))
          } else {
            println(json.stringify())
          }
        }
      }
      if summary_only {
        for group in @benchmarks.summarize_grouped(records[:]) {
          let record = group.representative
          let output : Json = if upstream {
            upstream_summary(record, group.summary)
          } else {
            {
              "problem": @json.to_json(record.problem),
              "algorithm": @json.to_json(record.algorithm),
              "dimension": @json.to_json(record.dimension),
              "budget": @json.to_json(record.budget),
              "derivative_mode": @json.to_json(record.derivative_mode),
              "initialization": @json.to_json(record.initialization),
              "transformation": @json.to_json(record.transformation),
              "noise": @json.to_json(record.noise),
              "summary": @json.to_json(group.summary),
            }
          }
          println(output.stringify())
        }
      }
    }
  }
  if errors > 0 {
    raise @benchmarks.BenchmarkError::NumericalFailure(
      "\{errors} benchmark runs failed; completed records were emitted",
    )
  }
}
