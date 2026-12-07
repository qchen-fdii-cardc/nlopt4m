///|
fn validate_arguments(
  args : ArrayView[String],
) -> Unit raise @benchmarks.BenchmarkError {
  let mut i = 0
  let mut started = false
  while i < args.length() {
    let arg = args[i]
    if !started && !arg.has_prefix("--") {
      i += 1
      continue
    }
    started = true
    match arg {
      "--catalog"
      | "--nlopt-catalog"
      | "--starts"
      | "--sphere-records"
      | "--comparison-records"
      | "--summary"
      | "--csv"
      | "--upstream-records"
      | "--reference-start" => i += 1
      "--shift" | "--rotate" => {
        i += 1
        if i < args.length() && !args[i].has_prefix("--") {
          if args[i] != "on" && args[i] != "off" {
            raise @benchmarks.BenchmarkError::InvalidInput(
              "switch \{arg} must be on or off",
            )
          }
          i += 1
        }
      }
      "--suite"
      | "--problem"
      | "--algorithms"
      | "--seeds"
      | "--dimension"
      | "--budget-per-dimension"
      | "--instance-seed"
      | "--noise"
      | "--noise-level"
      | "--noise-seed" => {
        if i + 1 >= args.length() || args[i + 1].has_prefix("--") {
          raise @benchmarks.BenchmarkError::InvalidInput(
            "option \{arg} requires a value",
          )
        }
        i += 2
      }
      _ =>
        raise @benchmarks.BenchmarkError::InvalidInput(
          "unknown argument \{arg}",
        )
    }
  }
  if args.contains("--nlopt-catalog") {
    let options = args.filter(arg => arg.has_prefix("--"))
    if options.length() != 1 {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "--nlopt-catalog cannot be combined with other options",
      )
    }
  }
  if args.contains("--starts") {
    let mut starts = 0
    for arg in args {
      if arg == "--starts" {
        starts += 1
      } else if arg.has_prefix("--") {
        match arg {
          "--problem"
          | "--suite"
          | "--catalog"
          | "--seeds"
          | "--dimension"
          | "--reference-start" => ()
          _ =>
            raise @benchmarks.BenchmarkError::InvalidInput(
              "--starts cannot be combined with \{arg}",
            )
        }
      }
    }
    if starts != 1 {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "--starts must be specified once",
      )
    }
  }
  if args.contains("--sphere-records") || args.contains("--comparison-records") {
    let option = if args.contains("--sphere-records") {
      "--sphere-records"
    } else {
      "--comparison-records"
    }
    let mut count = 0
    for arg in args {
      if arg == option {
        count += 1
      } else if arg.has_prefix("--") {
        match arg {
          "--problem"
          | "--algorithms"
          | "--seeds"
          | "--dimension"
          | "--budget-per-dimension"
          | "--reference-start" => ()
          _ =>
            raise @benchmarks.BenchmarkError::InvalidInput(
              "\{option} cannot be combined with \{arg}",
            )
        }
      }
    }
    if count != 1 {
      raise @benchmarks.BenchmarkError::InvalidInput(
        "\{option} must be specified once",
      )
    }
  }
}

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
