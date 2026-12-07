///|
fn selected_problems(
  args : ArrayView[String],
) -> Array[@benchmarks.Problem] raise {
  let suite = option_value(args, "--suite")
  let problem = option_value(args, "--problem")
  if problem is Some(id) {
    if suite is Some(_) || args.contains("--catalog") {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "--problem cannot be combined with a suite",
      )
    }
    for candidate in @benchmarks.catalog() {
      if candidate.id() == id {
        return [candidate]
      }
    }
    raise @benchmarks.BenchmarkError::InvalidInput("unknown benchmark problem")
  }
  if suite is Some(_) && args.contains("--catalog") {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "--catalog cannot be combined with --suite",
    )
  }
  match suite {
    None | Some("smoke") => select_problems(args.contains("--catalog"))
    Some("all") => @benchmarks.catalog()
    Some("smooth") =>
      @benchmarks.catalog().filter(p => {
        p.group() != Global && p.group() != Constrained
      })
    Some("global") => @benchmarks.catalog().filter(p => p.group() is Global)
    Some(_) =>
      raise @benchmarks.BenchmarkError::InvalidInput("unknown benchmark suite")
  }
}

///|
fn selected_algorithms(
  args : ArrayView[String],
) -> Array[@benchmarks.BenchmarkAlgorithm] raise {
  let defaults : Array[@benchmarks.BenchmarkAlgorithm] = [
    Bfgs,
    Lbfgs,
    DifferentialEvolution,
    ParticleSwarm,
    PatternSearch,
    NelderMead,
  ]
  guard option_value(args, "--algorithms") is Some(names) else {
    return defaults
  }
  let selected = []
  let available = defaults.copy()
  available.push(ExternalPattern)
  available.push(Direct)
  for name in names.split(",") {
    let mut found = false
    for algorithm in available {
      if algorithm.id() == name.to_owned() {
        if selected.contains(algorithm) {
          raise @benchmarks.BenchmarkError::InvalidInput(
            "duplicate benchmark algorithm",
          )
        }
        selected.push(algorithm)
        found = true
        break
      }
    }
    if !found {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "unknown benchmark algorithm",
      )
    }
  }
  selected
}

///|
fn selected_seeds(args : ArrayView[String]) -> Array[UInt64] raise {
  guard option_value(args, "--seeds") is Some(text) else {
    return [0UL, 1UL, 2UL]
  }
  let parts = text.split("..").to_array()
  if parts.length() == 1 {
    return [@string.parse_uint64(parts[0])]
  }
  if parts.length() != 2 {
    raise @benchmarks.BenchmarkError::InvalidInput("invalid seed range")
  }
  let first = @string.parse_uint64(parts[0])
  let end = @string.parse_uint64(parts[1])
  if first >= end || end - first > 10000UL {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "seed range must contain 1 to 10000 values",
    )
  }
  let seeds = []
  let mut seed = first
  while seed < end {
    seeds.push(seed)
    seed += 1UL
  }
  seeds
}

///|
fn switch_value(args : ArrayView[String], name : String) -> Bool raise {
  let mut seen = false
  let mut enabled = false
  for i in 0..<args.length() {
    if args[i] == name {
      if seen {
        raise @benchmarks.BenchmarkError::InvalidInput(
          "duplicate switch \{name}",
        )
      }
      seen = true
      enabled = if i + 1 < args.length() && args[i + 1] == "off" {
        false
      } else {
        true
      }
    }
  }
  enabled
}
