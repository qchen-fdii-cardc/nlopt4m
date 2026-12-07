///|
fn invalid(message : String) -> Unit raise @benchmarks.BenchmarkError {
  raise @benchmarks.BenchmarkError::InvalidInput(message)
}

///|
fn seed_value(seed : Json) -> UInt64 raise {
  guard seed is Number(_, ..) else {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "seed must be an unsigned integer",
    )
  }
  let text = seed.stringify()
  @string.parse_uint64(text[:])
}

///|
fn without_nulls(json : Json, names : ArrayView[String]) -> Json raise {
  guard json is Object(fields) else {
    raise @benchmarks.BenchmarkError::InvalidInput("expected record object")
  }
  let copy = fields.copy()
  for name in names {
    if copy.get(name) is Some(Null) {
      copy.remove(name)
    }
  }
  Json::object(copy)
}

///|
fn decode_local(json : Json) -> LocalInput raise {
  guard json is Object(fields) && fields.get("run") is Some(run) else {
    raise @benchmarks.BenchmarkError::InvalidInput("missing local run object")
  }
  let copy = fields.copy()
  copy["run"] = without_nulls(run, [
    "best_value", "best_x", "hit_evaluation", "hit_seconds", "error", "transformation",
    "noise", "noise_stream_seed", "observed_best", "recommendation",
  ])
  @json.from_json(Json::object(copy))
}

///|
fn decode_reference(json : Json) -> ReferenceInput raise {
  @json.from_json(
    without_nulls(json, [
      "solver_bounds", "initial_step", "vector_storage", "hit_evaluation", "hit_seconds",
      "best_within_budget", "best_x_within_budget", "target_hits",
    ]),
  )
}

///|
fn same_point(a : ArrayView[Double], b : ArrayView[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i].reinterpret_as_uint64() != b[i].reinterpret_as_uint64() {
      return false
    }
  }
  true
}

///|
fn valid_hit(
  hit : Int32?,
  time : Double?,
  evaluations : Int32,
  seconds : Double,
) -> Bool {
  match (hit, time) {
    (None, None) => true
    (Some(h), Some(t)) =>
      h > 0 && h <= evaluations && t.is_finite() && t >= 0.0 && t <= seconds
    _ => false
  }
}

///|
fn comparison_value(
  problem : @benchmarks.Problem,
  x : ArrayView[Double],
) -> Double {
  let mut value = 0.0
  match problem {
    Sphere =>
      for coordinate in x {
        value += coordinate * coordinate
      }
    Rosenbrock =>
      for i in 0..<(x.length() - 1) {
        let a = x[i] - 1.0
        let b = x[i + 1] - x[i] * x[i]
        value += a * a + 100.0 * b * b
      }
    Rastrigin =>
      for coordinate in x {
        let angle = 2.0 * @math.PI * coordinate
        value += coordinate * coordinate + 10.0 * (1.0 - @math.cos(angle))
      }
    Booth => {
      let a = x[0] + 2.0 * x[1] - 7.0
      let b = 2.0 * x[0] + x[1] - 5.0
      value = a * a + b * b
    }
    _ => abort("unsupported comparison problem")
  }
  value
}

///|
fn valid_best(
  value : Double?,
  point : Array[Double]?,
  dimension : Int32,
  problem : @benchmarks.Problem,
  limit : Double,
) -> Bool {
  match (value, point) {
    (None, None) => true
    (Some(value), Some(x)) => {
      if !value.is_finite() ||
        x.length() != dimension ||
        x.any(v => !v.is_finite() || v < -limit || v > limit) {
        return false
      }
      let expected = comparison_value(problem, x[:])
      (value - expected).abs() <= 1.0e-12 * (1.0 + expected.abs()) &&
      (value <= 1.0e-2) == (expected <= 1.0e-2) &&
      (value <= 1.0e-4) == (expected <= 1.0e-4) &&
      (value <= 1.0e-6) == (expected <= 1.0e-6)
    }
    _ => false
  }
}

///|
fn compare_pair(local_json : Json, reference_json : Json) -> Json raise {
  let local_input = decode_local(local_json)
  let reference = decode_reference(reference_json)
  let start = local_input.start
  let run = local_input.run
  let (problem, limit) : (@benchmarks.Problem, Double) = match start.problem {
    "sphere" => (Sphere, 5.0)
    "rosenbrock" => (Rosenbrock, 3.0)
    "rastrigin" => (Rastrigin, 5.12)
    "booth" => (Booth, 10.0)
    _ => {
      invalid("unsupported comparison problem")
      (Sphere, 5.0)
    }
  }
  let seed = seed_value(start.seed)
  let reference_seed = seed_value(reference.seed)
  let run_seed = @string.parse_uint64(run.seed[:])
  if start.dimension < (if problem is Rosenbrock { 2 } else { 1 }) ||
    (problem is Booth && start.dimension != 2) ||
    start.dimension > 128 {
    invalid("invalid comparison dimension")
  }
  let expected_start = match start.initialization {
    "reference-chacha8" =>
      @benchmarks.benchmark_start(
        problem,
        seed,
        dimension=start.dimension,
        reference_start=true,
      )
    "benchmark-splitmix64" =>
      @benchmarks.benchmark_start(problem, seed, dimension=start.dimension)
    "box-center" => Array::make(start.dimension, 0.0)
    _ =>
      raise @benchmarks.BenchmarkError::InvalidInput(
        "unknown starting-point initialization",
      )
  }
  if local_input.schema_version != 1 ||
    local_input.implementation != "nlopt4m" ||
    (reference.schema_version != 2 && reference.schema_version != 3) ||
    (!(problem is Sphere) && reference.schema_version != 3) ||
    run.problem !=
    (match problem {
      Sphere => "Sphere"
      Rosenbrock => "Rosenbrock"
      Rastrigin => "Rastrigin"
      Booth => "Booth"
      _ => abort("unsupported comparison problem")
    }) ||
    reference.problem != start.problem ||
    start.dimension < (if problem is Rosenbrock { 2 } else { 1 }) ||
    start.dimension > 128 ||
    start.dimension != run.dimension ||
    start.dimension != reference.dimension ||
    start.initialization != run.initialization ||
    start.initialization != reference.initialization ||
    (start.initialization == "box-center") != (run.algorithm == "Direct") ||
    seed != reference_seed ||
    seed != run_seed ||
    run.seed != seed.to_string() ||
    run.budget < 1 ||
    run.budget % start.dimension != 0 ||
    run.budget != reference.budget ||
    run.reference_value != 0.0 ||
    run.target_value != 1.0e-6 ||
    run.target_value != reference.target_value ||
    !same_point(start.x[:], reference.initial[:]) ||
    !same_point(start.x[:], expected_start[:]) ||
    reference.scoring_bounds != [-limit, limit] ||
    run.transformation is Some(_) ||
    run.noise is Some(_) ||
    run.noise_stream_seed is Some(_) ||
    run.noise_draws != 0 ||
    run.validation_evaluations != 0 ||
    run.observed_best is Some(_) ||
    run.recommendation is Some(_) {
    invalid("comparison experiment inputs do not match")
  }
  let family = match (run.algorithm, reference.algorithm) {
    ("Bfgs", "NLOPT_LD_VAR1" | "NLOPT_LD_VAR2") if reference.solver_bounds
      is None &&
      reference.initial_step is None &&
      reference.vector_storage is None &&
      (
        run.derivative_mode == "analytic-forward-chain-rule" ||
        (
          run.evaluations == 0 &&
          run.gradient_calls == 0 &&
          run.error is Some(_) &&
          run.derivative_mode == "value-only"
        )
      ) =>
      if reference.algorithm == "NLOPT_LD_VAR1" {
        "bfgs-var1"
      } else {
        "bfgs-var2"
      }
    ("Lbfgs", "NLOPT_LD_LBFGS") if reference.solver_bounds is None &&
      reference.initial_step is None &&
      reference.vector_storage is Some(10) &&
      (
        run.derivative_mode == "analytic-forward-chain-rule" ||
        (
          run.evaluations == 0 &&
          run.gradient_calls == 0 &&
          run.error is Some(_) &&
          run.derivative_mode == "value-only"
        )
      ) => "lbfgs"
    ("NelderMead", "NLOPT_LN_NELDERMEAD") if reference.solver_bounds
      is Some(bounds) &&
      bounds == [-limit, limit] &&
      reference.initial_step is Some(step) &&
      step == 0.1 * (2.0 * limit) &&
      reference.vector_storage is None &&
      reference.gradient_calls == 0 &&
      run.gradient_calls == 0 &&
      run.derivative_mode == "value-only" => "nelder-mead"
    ("Direct", "NLOPT_GN_DIRECT") if reference.solver_bounds is Some(bounds) &&
      bounds == [-limit, limit] &&
      reference.initial_step is None &&
      reference.vector_storage is None &&
      start.initialization == "box-center" &&
      reference.gradient_calls == 0 &&
      run.gradient_calls == 0 &&
      run.derivative_mode == "value-only" => "direct"
    _ =>
      raise @benchmarks.BenchmarkError::InvalidInput(
        "comparison algorithm settings do not match",
      )
  }
  if reference.runtime_version == "" ||
    (reference.phase != "setup" && reference.phase != "optimize") ||
    (
      reference.phase == "setup" &&
      (reference.result > 0 || reference.evaluations != 0)
    ) ||
    reference.result == 0 ||
    run.evaluations < 0 ||
    run.evaluations > run.budget ||
    reference.evaluations < 0 ||
    reference.nlopt_evaluations != reference.evaluations ||
    reference.gradient_calls < 0 ||
    reference.gradient_calls > reference.evaluations ||
    run.gradient_calls < 0 ||
    run.termination == "" ||
    (run.evaluations > 0 && run.best_value is None) ||
    (
      reference.within_budget_evaluations > 0 &&
      reference.best_within_budget is None
    ) ||
    !run.seconds.is_finite() ||
    run.seconds < 0.0 ||
    !reference.seconds.is_finite() ||
    reference.seconds < 0.0 ||
    !reference.within_budget_seconds.is_finite() ||
    reference.within_budget_seconds < 0.0 ||
    reference.within_budget_seconds > reference.seconds ||
    reference.within_budget_evaluations !=
    (if reference.evaluations < reference.budget {
      reference.evaluations
    } else {
      reference.budget
    }) ||
    !valid_hit(
      run.hit_evaluation,
      run.hit_seconds,
      run.evaluations,
      run.seconds,
    ) ||
    !valid_hit(
      reference.hit_evaluation,
      reference.hit_seconds,
      reference.evaluations,
      reference.seconds,
    ) ||
    !valid_best(run.best_value, run.best_x, run.dimension, problem, limit) ||
    !valid_best(
      reference.best_within_budget,
      reference.best_x_within_budget,
      reference.dimension,
      problem,
      limit,
    ) {
    invalid("invalid comparison run accounting")
  }
  let reference_hit = match reference.hit_evaluation {
    Some(hit) => hit <= reference.budget
    None => false
  }
  let local_hit = run.hit_evaluation is Some(_)
  let initial_value = comparison_value(problem, start.x[:])
  if reference.hit_within_budget != reference_hit ||
    (run.best_value is Some(best) && best > initial_value) ||
    (reference.best_within_budget is Some(best) && best > initial_value) ||
    (
      run.evaluations > 0 &&
      (run.hit_evaluation is Some(1)) != (initial_value <= run.target_value)
    ) ||
    (
      reference.evaluations > 0 &&
      (reference.hit_evaluation is Some(1)) !=
      (initial_value <= reference.target_value)
    ) ||
    reference_hit !=
    (
      reference.best_within_budget is Some(best) &&
      best <= reference.target_value
    ) ||
    local_hit != (run.best_value is Some(best) && best <= run.target_value) ||
    (
      reference_hit &&
      reference.hit_seconds is Some(time) &&
      time > reference.within_budget_seconds
    ) {
    invalid("target hit disagrees with the observed best")
  }
  let local_cost = run.hit_evaluation.unwrap_or(run.evaluations)
  let reference_cost = if reference_hit {
    reference.hit_evaluation.unwrap()
  } else {
    reference.within_budget_evaluations
  }
  let local_seconds = run.hit_seconds.unwrap_or(run.seconds)
  let reference_seconds = if reference_hit {
    reference.hit_seconds.unwrap()
  } else {
    reference.within_budget_seconds
  }
  {
    "schema_version": @json.to_json(2),
    "problem": @json.to_json(start.problem),
    "family": @json.to_json(family),
    "seed": start.seed,
    "dimension": @json.to_json(start.dimension),
    "budget": @json.to_json(run.budget),
    "target_value": @json.to_json(run.target_value),
    "local_hit": @json.to_json(local_hit),
    "reference_hit": @json.to_json(reference_hit),
    "local_cost_evaluations": @json.to_json(local_cost),
    "reference_cost_evaluations": @json.to_json(reference_cost),
    "local_cost_seconds": @json.to_json(local_seconds),
    "reference_cost_seconds": @json.to_json(reference_seconds),
    "local_termination": @json.to_json(run.termination),
    "local_error": match run.error {
      Some(message) => @json.to_json(message)
      None => Json::null()
    },
    "reference_result": @json.to_json(reference.result),
    "targets": @json.to_json(target_results(run, reference, initial_value)),
    "local": local_json,
    "reference": reference_json,
  }
}
