///|
fn parse_records(lines : ArrayView[String]) -> Array[Json] raise {
  [
    for line in lines => {
      @json.parse(
        line[:],
        reject_duplicate_keys=true,
        preserve_number_repr=true,
      )
    }
  ]
}

///|
fn reference_key(
  reference : ReferenceInput,
) -> (String, String, UInt64, Int32, Int32, String) raise {
  let family = match reference.algorithm {
    "NLOPT_LD_LBFGS" => "Lbfgs"
    "NLOPT_LD_VAR1" | "NLOPT_LD_VAR2" => "Bfgs"
    "NLOPT_LN_NELDERMEAD" => "NelderMead"
    "NLOPT_GN_DIRECT" => "Direct"
    _ =>
      raise @benchmarks.BenchmarkError::InvalidInput(
        "unsupported reference algorithm",
      )
  }
  (
    reference.problem,
    family,
    seed_value(reference.seed),
    reference.dimension,
    reference.budget,
    reference.initialization,
  )
}

///|
fn local_key(
  local_input : LocalInput,
) -> (String, String, UInt64, Int32, Int32, String) raise {
  (
    local_input.start.problem,
    local_input.run.algorithm,
    seed_value(local_input.start.seed),
    local_input.start.dimension,
    local_input.run.budget,
    local_input.start.initialization,
  )
}

///|
fn compare_records(
  locals : ArrayView[Json],
  references : ArrayView[Json],
) -> Array[Json] raise {
  if locals.is_empty() || locals.length() != references.length() {
    invalid("the local and reference record counts must match and be nonzero")
  }
  let decoded : Array[ReferenceInput] = references.map(decode_reference)
  let used = Array::make(references.length(), false)
  let indices : Map[(String, String, UInt64, Int32, Int32, String), Int32] = Map([],
  )
  for i in 0..<decoded.length() {
    let key = reference_key(decoded[i])
    if indices.contains(key) {
      invalid("duplicate reference records")
    }
    indices[key] = i
  }
  let mut version : String? = None
  let output = []
  for local_json in locals {
    let local_input = decode_local(local_json)
    guard indices.get(local_key(local_input)) is Some(matched) else {
      raise @benchmarks.BenchmarkError::InvalidInput("missing reference record")
    }
    if used[matched] {
      invalid("missing reference or duplicate local record")
    }
    let reference = decoded[matched]
    if version is Some(previous) && previous != reference.runtime_version {
      invalid("mixed NLopt runtime versions")
    }
    version = Some(reference.runtime_version)
    output.push(compare_pair(local_json, references[matched]))
    used[matched] = true
  }
  output
}

///|
async fn main {
  let args = @env.args()
  let summary = args.length() > 1 &&
    (
      args[1] == "--summary" ||
      args[1] == "--targets-summary" ||
      args[1] == "--summary-intervals" ||
      args[1] == "--targets-summary-intervals"
    )
  let all_targets = args.length() > 1 &&
    (args[1] == "--targets-summary" || args[1] == "--targets-summary-intervals")
  let intervals = args.length() > 1 &&
    (
      args[1] == "--summary-intervals" ||
      args[1] == "--targets-summary-intervals"
    )
  let start = if summary { 2 } else { 1 }
  if args.length() < start + 2 {
    invalid(
      "usage: sphere_compare [--summary|--targets-summary|--summary-intervals|--targets-summary-intervals] LOCAL.jsonl REFERENCE.jsonl...",
    )
  }
  let local_rows = parse_records(@fs.read_lines(args[start])[:])
  let references = []
  for path in args[start + 1:] {
    let rows = parse_records(@fs.read_lines(path)[:])
    for row in rows {
      references.push(row)
    }
  }
  let pairs = compare_records(local_rows[:], references[:])
  let output = if summary {
    summarize_pairs(pairs[:], all_targets~, intervals~)
  } else {
    pairs
  }
  for record in output {
    println(record.stringify())
  }
}
