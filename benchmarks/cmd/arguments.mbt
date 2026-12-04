///|
fn option_value(args : ArrayView[String], name : String) -> String? raise {
  let mut result = None
  for i in 0..<args.length() {
    if args[i] == name {
      if result is Some(_) ||
        i + 1 >= args.length() ||
        args[i + 1].has_prefix("--") {
        raise @benchmarks.BenchmarkError::InvalidInput(
          "option \{name} requires exactly one value",
        )
      }
      result = Some(args[i + 1])
    }
  }
  result
}

///|
fn noise_options(args : ArrayView[String]) -> @benchmarks.NoiseOptions? raise {
  let distribution = option_value(args, "--noise").unwrap_or("none")
  let level_text = option_value(args, "--noise-level")
  let seed_text = option_value(args, "--noise-seed")
  let level = match level_text {
    Some(value) => @string.parse_double(value[:])
    None => 0.0
  }
  let seed = match seed_text {
    Some(value) => @string.parse_uint64(value[:])
    None => 0UL
  }
  if distribution == "none" {
    if level != 0.0 {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "disabled noise requires zero level",
      )
    }
    return None
  }
  let kind = match distribution {
    "gaussian" => @benchmarks.Gaussian
    "uniform" => @benchmarks.Uniform
    "laplace" => @benchmarks.Laplace
    _ =>
      raise @benchmarks.BenchmarkError::InvalidInput(
        "invalid noise distribution",
      )
  }
  if !level.is_finite() || level <= 0.0 {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "enabled noise requires a positive finite level",
    )
  }
  Some({ distribution: kind, standard_deviation: level, seed, })
}
