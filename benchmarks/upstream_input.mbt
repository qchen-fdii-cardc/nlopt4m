///|
/// Environment metadata carried by an imported upstream benchmark record.
#derive(Debug, Eq, FromJson, ToJson)
pub(all) struct BenchmarkEnvironment {
  os : String
  architecture : String
  cpu : String
  rustc : String
  package_version : String
  profile : String
  revision : String
}

///|
/// An upstream record with its schema version and environment preserved.
/// The upstream schema does not identify the initialization stream.
#derive(Debug)
pub(all) struct ImportedRun {
  record : RunRecord
  schema_version : Int32
  group : String
  environment : BenchmarkEnvironment
}

///|
#derive(FromJson)
priv struct InputHistory {
  evaluation : Int32
  seconds : Double
  best_value : Double
}

///|
#derive(FromJson)
priv struct InputPoint {
  x : Array[Double]
  observed_value : Double
  true_value : Double
  feasible : Bool
}

///|
#derive(FromJson)
priv struct InputObservation {
  evaluation : Int32
  point : InputPoint
}

///|
#derive(FromJson)
priv struct InputTransformation {
  version : Int32
  seed : Json
  shift_enabled : Bool
  rotation_enabled : Bool
  shift : Array[Double]
  rotation : Array[Array[Double]]
}

///|
#derive(FromJson)
priv struct InputNoise {
  version : Int32
  distribution : String
  standard_deviation : Double
  seed : Json
}

///|
#derive(FromJson)
priv struct InputRun {
  schema_version : Int32
  problem : String
  group : String
  algorithm : String
  seed : Json
  dimension : Int32
  budget : Int32
  evaluations : Int32
  gradient_calls : Int32
  derivative_mode : String
  reference_value : Double
  target_value : Double
  best_value : Double?
  best_x : Array[Double]?
  hit_evaluation : Int32?
  hit_seconds : Double?
  seconds : Double
  termination : String
  error : String?
  history : Array[InputHistory]
  environment : BenchmarkEnvironment
  transformation : InputTransformation?
  noise : InputNoise?
  noise_stream_seed : Json?
  noise_draws : Int32?
  observed_best : InputObservation?
  recommendation : InputPoint?
  validation_evaluations : Int32?
}

///|
fn check_input_fields(
  json : Json,
  allowed : ArrayView[String],
  label : String,
) -> Unit raise BenchmarkError {
  guard json is Object(fields) else {
    raise BenchmarkError::InvalidInput("\{label} must be an object")
  }
  for key, _ in fields {
    if !allowed.contains(key) {
      raise BenchmarkError::InvalidInput("unknown \{label} field \{key}")
    }
  }
}

///|
fn input_seed(value : Json) -> UInt64 raise BenchmarkError {
  guard value is Number(_, ..) else {
    raise BenchmarkError::InvalidInput("seed must be an unsigned JSON integer")
  }
  let text = value.stringify()
  @string.parse_uint64(text[:]) catch {
    _ => raise BenchmarkError::InvalidInput("invalid unsigned seed")
  }
}

///|
fn check_input_integers(
  json : Json,
  keys : ArrayView[String],
) -> Unit raise BenchmarkError {
  guard json is Object(fields) else {
    raise BenchmarkError::InvalidInput("integer fields require an object")
  }
  for key in keys {
    if fields.get(key) is Some(value) && !(value is Null) {
      if input_seed(value) > 2147483647UL {
        raise BenchmarkError::InvalidInput("integer field \{key} exceeds Int32")
      }
    }
  }
}

///|
fn input_point(point : InputPoint) -> ScoredPoint {
  {
    x: point.x,
    observed_value: point.observed_value,
    true_value: point.true_value,
    feasible: point.feasible,
  }
}

///|
fn decode_upstream_record(json : Json) -> ImportedRun raise BenchmarkError {
  check_input_fields(
    json,
    [
      "schema_version", "problem", "group", "algorithm", "seed", "dimension", "budget",
      "evaluations", "gradient_calls", "derivative_mode", "reference_value", "target_value",
      "best_value", "best_x", "hit_evaluation", "hit_seconds", "seconds", "termination",
      "error", "history", "environment", "transformation", "noise", "noise_stream_seed",
      "noise_draws", "observed_best", "recommendation", "validation_evaluations",
    ],
    "record",
  )
  check_input_integers(json, [
    "schema_version", "dimension", "budget", "evaluations", "gradient_calls", "hit_evaluation",
    "noise_draws", "validation_evaluations",
  ])
  guard json is Object(fields) else {
    raise BenchmarkError::InvalidInput("missing benchmark environment")
  }
  if fields.get("transformation") is Some(value) && !(value is Null) {
    check_input_fields(
      value,
      [
        "version", "seed", "shift_enabled", "rotation_enabled", "shift", "rotation",
      ],
      "transformation",
    )
    check_input_integers(value, ["version"])
  }
  if fields.get("noise") is Some(value) && !(value is Null) {
    check_input_fields(
      value,
      ["version", "distribution", "standard_deviation", "seed"],
      "noise",
    )
    check_input_integers(value, ["version"])
  }
  if fields.get("history") is Some(Array(history)) {
    for entry in history {
      check_input_integers(entry, ["evaluation"])
    }
  }
  if fields.get("observed_best") is Some(value) && !(value is Null) {
    check_input_fields(value, ["evaluation", "point"], "observation")
    check_input_integers(value, ["evaluation"])
    if value is Object(observation) && observation.get("point") is Some(point) {
      check_input_fields(
        point,
        ["x", "observed_value", "true_value", "feasible"],
        "point",
      )
    }
  }
  if fields.get("recommendation") is Some(value) && !(value is Null) {
    check_input_fields(
      value,
      ["x", "observed_value", "true_value", "feasible"],
      "point",
    )
  }
  for
    key in [
      "best_value", "best_x", "hit_evaluation", "hit_seconds", "error", "transformation",
      "noise", "noise_stream_seed", "observed_best", "recommendation",
    ] {
    if fields.get(key) is Some(Null) {
      fields.remove(key)
    }
  }
  let input : InputRun = @json.from_json(json) catch {
    error =>
      raise BenchmarkError::InvalidInput("invalid record: \{Repr(error)}")
  }
  let mut selected_problem = None
  for candidate in catalog() {
    if candidate.id() == input.problem {
      selected_problem = Some(candidate)
      break
    }
  }
  let problem = match selected_problem {
    Some(p) => p
    None => raise BenchmarkError::InvalidInput("unknown benchmark problem")
  }
  let algorithms : Array[BenchmarkAlgorithm] = [
    Bfgs,
    Lbfgs,
    DifferentialEvolution,
    ParticleSwarm,
    PatternSearch,
    NelderMead,
    ExternalPattern,
    Direct,
  ]
  let mut selected_algorithm = None
  for candidate in algorithms {
    if candidate.id() == input.algorithm {
      selected_algorithm = Some(candidate)
      break
    }
  }
  let algorithm = match selected_algorithm {
    Some(a) => a
    None => raise BenchmarkError::InvalidInput("unknown benchmark algorithm")
  }
  let transformation : Transformation? = match input.transformation {
    None => None
    Some(t) =>
      Some({
        version: t.version,
        seed: input_seed(t.seed),
        shift_enabled: t.shift_enabled,
        rotation_enabled: t.rotation_enabled,
        shift: t.shift,
        rotation: t.rotation,
      })
  }
  let noise = match input.noise {
    None => None
    Some(n) => {
      if n.version != 1 {
        raise BenchmarkError::InvalidInput("unsupported noise version")
      }
      let distribution = match n.distribution {
        "gaussian" => Gaussian
        "uniform" => Uniform
        "laplace" => Laplace
        _ => raise BenchmarkError::InvalidInput("invalid noise distribution")
      }
      Some({
        distribution,
        standard_deviation: n.standard_deviation,
        seed: input_seed(n.seed),
      })
    }
  }
  let record : RunRecord = {
    problem,
    algorithm,
    seed: input_seed(input.seed),
    dimension: input.dimension,
    budget: input.budget,
    evaluations: input.evaluations,
    gradient_calls: input.gradient_calls,
    derivative_mode: input.derivative_mode,
    initialization: "upstream-unspecified",
    transformation,
    noise,
    noise_stream_seed: match input.noise_stream_seed {
      Some(seed) => Some(input_seed(seed))
      None => None
    },
    noise_draws: input.noise_draws.unwrap_or(0),
    observed_best: input.observed_best.map(observation => {
      evaluation: observation.evaluation,
      point: input_point(observation.point),
    }),
    recommendation: input.recommendation.map(input_point),
    validation_evaluations: input.validation_evaluations.unwrap_or(0),
    reference_value: input.reference_value,
    target_value: input.target_value,
    best_value: input.best_value,
    best_x: input.best_x,
    hit_evaluation: input.hit_evaluation,
    hit_seconds: input.hit_seconds,
    seconds: input.seconds,
    history: input.history.map(h => {
      evaluation: h.evaluation,
      seconds: h.seconds,
      best_value: h.best_value,
    }),
    termination: input.termination,
    error: input.error,
  }
  validate_imported_run(record, input.schema_version)
  {
    record,
    schema_version: input.schema_version,
    group: input.group,
    environment: input.environment,
  }
}

///|
fn parse_upstream_json(line : StringView) -> ImportedRun raise {
  let json = @json.parse(
    line,
    reject_duplicate_keys=true,
    preserve_number_repr=true,
  )
  decode_upstream_record(json)
}

///|
/// Decode and validate newline-delimited nlopt4r records. Seeds retain their
/// full unsigned 64-bit precision. Line numbers are included in errors.
pub fn read_upstream_jsonl(
  text : StringView,
) -> Array[ImportedRun] raise BenchmarkError {
  let lines = text.split("\n").to_array()
  let result = []
  for i in 0..<lines.length() {
    let line = lines[i]
    if i == lines.length() - 1 && line.length() == 0 {
      break
    }
    let record = parse_upstream_json(line) catch {
      error =>
        raise BenchmarkError::InvalidInput("line \{i + 1}: \{Repr(error)}")
    }
    result.push(record)
  }
  if result.is_empty() {
    raise BenchmarkError::InvalidInput("no benchmark records")
  }
  result
}
