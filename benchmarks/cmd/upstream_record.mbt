///|
fn unsigned_number(value : UInt64) -> Json {
  Json::number(value.to_double(), repr=value.to_string())
}

///|
fn upstream_record(record : @benchmarks.RunRecord) -> Json {
  guard @json.to_json(record) is Object(fields) else {
    abort("benchmark record must serialize as an object")
  }
  fields.remove("initialization")
  fields["schema_version"] = Json::number(3.0)
  fields["problem"] = Json::string(record.problem.id())
  fields["group"] = Json::string("\{Repr(record.problem.group())}")
  fields["algorithm"] = Json::string(record.algorithm.id())
  fields["seed"] = unsigned_number(record.seed)
  if record.derivative_mode == "counted-central-difference/noisy-values" {
    fields["derivative_mode"] = Json::string("counted-noisy-central-difference")
  }
  if record.error is Some(_) {
    fields["termination"] = Json::string("Failed")
  }
  fields["environment"] = Json::object({
    "os": Json::string("unavailable"),
    "architecture": Json::string("unavailable"),
    "cpu": Json::string("unavailable"),
    "rustc": Json::string("not applicable (MoonBit)"),
    "package_version": Json::string("unavailable"),
    "profile": Json::string("unavailable"),
    "revision": Json::string("unavailable"),
  })
  for
    key in [
      "best_value", "best_x", "hit_evaluation", "hit_seconds", "error", "transformation",
      "noise", "noise_stream_seed", "observed_best", "recommendation",
    ] {
    if !fields.contains(key) {
      fields[key] = Json::null()
    }
  }
  if record.transformation is Some(instance) {
    guard @json.to_json(instance) is Object(transformation) else {
      abort("benchmark transformation must serialize as an object")
    }
    transformation["seed"] = unsigned_number(instance.seed)
    fields["transformation"] = Json::object(transformation)
  }
  if record.noise is Some(options) {
    let distribution = match options.distribution {
      Gaussian => "gaussian"
      Uniform => "uniform"
      Laplace => "laplace"
    }
    fields["noise"] = Json::object({
      "version": Json::number(1.0),
      "distribution": Json::string(distribution),
      "standard_deviation": @json.to_json(options.standard_deviation),
      "seed": unsigned_number(options.seed),
    })
  }
  if record.noise_stream_seed is Some(seed) {
    fields["noise_stream_seed"] = unsigned_number(seed)
  }
  Json::object(fields)
}

///|
fn upstream_summary(
  record : @benchmarks.RunRecord,
  summary : @benchmarks.Summary,
) -> Json {
  guard upstream_record(record) is Object(record_fields) &&
    @json.to_json(summary) is Object(fields) else {
    abort("benchmark summary must serialize as an object")
  }
  for
    key in [
      "problem", "algorithm", "dimension", "budget", "target_value", "environment",
      "transformation", "noise", "derivative_mode",
    ] {
    fields[key] = record_fields[key]
  }
  if !fields.contains("ert_evaluations") {
    fields["ert_evaluations"] = Json::null()
  }
  if !fields.contains("ert_seconds") {
    fields["ert_seconds"] = Json::null()
  }
  Json::object(fields)
}
