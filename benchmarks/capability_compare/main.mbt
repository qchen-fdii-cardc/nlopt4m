///|
fn invalid(message : String) -> Unit raise @benchmarks.BenchmarkError {
  raise @benchmarks.BenchmarkError::InvalidInput(message)
}

///|
fn problem_class(name : String) -> @benchmarks.NloptProblemClass raise {
  match name {
    "box" | "active_box" =>
      {
        dimension: 2,
        bounds: FiniteBounds,
        inequalities: false,
        equalities: false,
      }
    "unbounded" =>
      {
        dimension: 2,
        bounds: NoBounds,
        inequalities: false,
        equalities: false,
      }
    "partial_bounds" =>
      {
        dimension: 2,
        bounds: PartiallyUnbounded,
        inequalities: false,
        equalities: false,
      }
    "box_inequality" =>
      {
        dimension: 2,
        bounds: FiniteBounds,
        inequalities: true,
        equalities: false,
      }
    "box_equality" =>
      {
        dimension: 2,
        bounds: FiniteBounds,
        inequalities: false,
        equalities: true,
      }
    "box_both" | "active_constraints" =>
      {
        dimension: 2,
        bounds: FiniteBounds,
        inequalities: true,
        equalities: true,
      }
    _ => {
      invalid("unknown probe case")
      {
        dimension: 0,
        bounds: NoBounds,
        inequalities: false,
        equalities: false,
      }
    }
  }
}

///|
fn compare_matrix(rows : ArrayView[Json]) -> Array[Json] raise {
  let catalog = @benchmarks.nlopt_catalog()
  let algorithms : Map[String, @benchmarks.NloptAlgorithm] = Map([])
  for algorithm in catalog {
    algorithms[algorithm.id] = algorithm
  }
  let seen : Map[(String, String), Bool] = Map([])
  let output : Array[Json] = []
  for row in rows {
    guard row
      is {
        "runtime_version": String("2.11.0"),
        "algorithm": String(id),
        "case": String(case_name),
        "dimension": Number(2.0, ..),
        "seed": Number(42.0, ..),
        "maxeval": Number(100.0, ..),
        "maxtime_seconds": Number(2.0, ..),
        "stopval": Number(0.000001, ..),
        "constraint_tolerance": Number(0.00000001, ..),
        "phase": String(phase),
        "step": String(step),
        "result": Number(result, ..),
        "initial": initial,
        "lower": lower,
        "upper": upper,
        "local_optimizer": local_optimizer,
        ..
      } &&
      algorithms.get(id) is Some(algorithm) else {
      invalid("invalid probe record or unexpected NLopt version/algorithm")
      continue
    }
    if seen.contains((id, case_name)) {
      invalid("duplicate probe case")
    }
    seen[(id, case_name)] = true
    let problem = problem_class(case_name)
    let expected_lower : Json = match case_name {
      "unbounded" => Json::null()
      "partial_bounds" => [@json.to_json(-2.0), Json::null()]
      _ => @json.to_json([-2.0, -2.0])
    }
    let expected_upper : Json = match case_name {
      "unbounded" => Json::null()
      "partial_bounds" => [@json.to_json(2.0), Json::null()]
      _ => @json.to_json([2.0, 2.0])
    }
    let expected_local : Json = if algorithm.subsidiary {
      @json.to_json("NLOPT_LN_COBYLA")
    } else {
      Json::null()
    }
    if initial != @json.to_json([1.0, 1.0]) ||
      lower != expected_lower ||
      upper != expected_upper ||
      local_optimizer != expected_local {
      invalid("probe configuration does not match the fixed matrix")
    }
    if !(result == -5.0 ||
      result == -4.0 ||
      result == -3.0 ||
      result == -2.0 ||
      result == -1.0 ||
      result == 1.0 ||
      result == 2.0 ||
      result == 3.0 ||
      result == 4.0 ||
      result == 5.0 ||
      result == 6.0) {
      invalid("unknown NLopt result code")
    }
    let (assessment, reason) = match algorithm.assess(problem) {
      Candidate => ("candidate", Json::null())
      NeedsSubsidiary => ("needs_subsidiary", Json::null())
      Incompatible(message) => ("incompatible", @json.to_json(message))
    }
    let outcome = if phase == "optimize" && step == "optimize" && result > 0.0 {
      "positive_status"
    } else if phase == "setup" &&
      (
        step == "objective" ||
        step == "lower_bounds" ||
        step == "upper_bounds" ||
        step == "inequality" ||
        step == "equality" ||
        step == "maxeval" ||
        step == "maxtime" ||
        step == "stopval" ||
        step == "local_optimizer"
      ) &&
      result < 0.0 {
      "setup_failure"
    } else if phase == "optimize" && step == "optimize" && result < 0.0 {
      "optimization_failure"
    } else {
      invalid("invalid probe phase or status")
      ""
    }
    output.push({
      "schema_version": @json.to_json(1),
      "nominal": @json.to_json(algorithm),
      "nominal_assessment": @json.to_json(assessment),
      "nominal_reason": reason,
      "probe_outcome": @json.to_json(outcome),
      "probe": row,
    })
  }
  let active_cases = rows.any(row => row is { "case": String("active_box"), .. })
  let constrained_cases = rows.any(row => {
    row is { "case": String("active_constraints"), .. }
  })
  for algorithm in catalog {
    for
      case_name in [
        "box", "unbounded", "partial_bounds", "box_inequality", "box_equality", "box_both",
      ] {
      if !seen.contains((algorithm.id, case_name)) {
        invalid("incomplete probe matrix")
      }
    }
    if active_cases && !seen.contains((algorithm.id, "active_box")) {
      invalid("incomplete active-bound probe cases")
    }
    if constrained_cases && !seen.contains((algorithm.id, "active_constraints")) {
      invalid("incomplete active-constraint probe cases")
    }
  }
  output
}

///|
async fn main {
  let args = @env.args()
  if args.length() != 2 {
    invalid("usage: capability_compare MATRIX.jsonl")
  }
  let rows = [
    for line in @fs.read_lines(args[1]) => {
      @json.parse(
        line[:],
        preserve_number_repr=true,
        reject_duplicate_keys=true,
      )
    }
  ]
  for record in compare_matrix(rows[:]) {
    println(record.stringify())
  }
}
