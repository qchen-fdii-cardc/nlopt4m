///|
let feasibility_tolerance : Double = 1.0e-8

///|
let target_value : Double = 1.062501

///|
let budget : Int32 = 100

///|
priv struct LocalMeasurements {
  mut evaluations : Int32
  mut hit : Int32?
  mut best : Double?
  mut best_x : Array[Double]?
}

///|
fn feasible(x : ArrayView[Double]) -> Bool {
  x.length() == 2 &&
  x.all(value => {
    value.is_finite() &&
    value >= -2.0 - feasibility_tolerance &&
    value <= 2.0 + feasibility_tolerance
  }) &&
  1.0 - x[0] <= feasibility_tolerance &&
  (x[1] - 0.25).abs() <= feasibility_tolerance
}

///|
fn objective(x : ArrayView[Double]) -> Double {
  x[0] * x[0] + x[1] * x[1]
}

///|
fn LocalMeasurements::record(
  self : LocalMeasurements,
  x : ArrayView[Double],
) -> Double {
  self.evaluations += 1
  let value = objective(x)
  if feasible(x) && value.is_finite() {
    if self.best is None || (self.best is Some(best) && value < best) {
      self.best = Some(value)
      self.best_x = Some(x.to_owned())
    }
    if self.hit is None && value <= target_value {
      self.hit = Some(self.evaluations)
    }
  }
  value
}

///|
fn[T : ToJson] optional_json(value : T?) -> Json {
  match value {
    Some(item) => @json.to_json(item)
    None => Json::null()
  }
}

///|
fn local_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let outcome : (String, String?, Int32?) = try {
    let result = @nlopt4m.sqp_with_restoration(
      x => {
        let value = state.record(x)
        {
          value,
          gradient: [2.0 * x[0], 2.0 * x[1]],
          constraints: {
            equalities: [x[1] - 0.25],
            inequalities: [
              x[0] - 1.0,
              x[0] + 2.0,
              2.0 - x[0],
              x[1] + 2.0,
              2.0 - x[1],
            ],
            equality_jacobian: [[0.0, 1.0]],
            inequality_jacobian: [
              [1.0, 0.0],
              [1.0, 0.0],
              [-1.0, 0.0],
              [0.0, 1.0],
              [0.0, -1.0],
            ],
          },
        }
      },
      [1.0, 1.0],
      gradient_tolerance=1.0e-8,
      feasibility_tolerance~,
      max_evaluations=budget,
    )
    if result.constrained.solution.evaluations != state.evaluations {
      fail("SQP callback count disagrees with its solution")
    }
    (
      "\{Repr(result.constrained.solution.termination)}",
      None,
      Some(result.subproblem_evaluations),
    )
  } catch {
    error => ("Error", Some("\{Repr(error)}"), None)
  }
  let json : Json = {
    "algorithm": "sqp_with_restoration",
    "bound_handling": "inequalities",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "subproblem_evaluations": optional_json(outcome.2),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.1 is Some(_))
}

///|
fn nlopt_slsqp_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let outcome : (String, String?, Double?, Array[Double]?, Double?, Bool?, Bool) = try {
    let result = @nlopt4m.nlopt_ld_slsqp(
      x => {
        value: state.record(x),
        gradient: [2.0 * x[0], 2.0 * x[1]],
        constraints: {
          equalities: [x[1] - 0.25],
          inequalities: [x[0] - 1.0],
          equality_jacobian: [[0.0, 1.0]],
          inequality_jacobian: [[1.0, 0.0]],
        },
      },
      [1.0, 1.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      equality_count=1,
      inequality_count=1,
      constraint_tolerance=feasibility_tolerance,
      max_evaluations=budget,
      target_value=1.0e-6,
    )
    if result.evaluations != state.evaluations {
      fail("NLopt-derived SLSQP callback count disagrees with its solution")
    }
    let failed = match result.termination {
      RoundoffLimited
      | Incompatible
      | SubproblemIterationLimit
      | IterationLimit => true
      _ => false
    }
    (
      "\{Repr(result.termination)}",
      None,
      Some(result.constraint_violation),
      Some(result.x),
      Some(result.value),
      Some(result.feasible),
      failed,
    )
  } catch {
    error => ("Error", Some("\{Repr(error)}"), None, None, None, None, true)
  }
  let json : Json = {
    "algorithm": "nlopt_ld_slsqp",
    "bound_handling": "native",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "reported_violation": optional_json(outcome.2),
    "reported_x": optional_json(outcome.3),
    "reported_value": optional_json(outcome.4),
    "reported_feasible": optional_json(outcome.5),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.6)
}

///|
fn cobyla_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let outcome : (String, String?) = try {
    let result = @nlopt4m.cobyla(
      x => {
        value: state.record(x),
        equalities: [x[1] - 0.25],
        inequalities: [x[0] - 1.0],
      },
      [1.0, 1.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      constraint_tolerance=feasibility_tolerance,
      max_evaluations=budget,
    )
    if result.evaluations != state.evaluations {
      fail("COBYLA-style callback count disagrees with its solution")
    }
    ("\{Repr(result.termination)}", None)
  } catch {
    error => ("Error", Some("\{Repr(error)}"))
  }
  let json : Json = {
    "algorithm": "cobyla",
    "bound_handling": "native",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "subproblem_evaluations": Json::null(),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.1 is Some(_))
}

///|
fn nlopt_cobyla_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let outcome : (String, String?, Double?, Array[Double]?, Double?, Bool?) = try {
    let result = @nlopt4m.nlopt_ln_cobyla(
      x => {
        value: state.record(x),
        equalities: [x[1] - 0.25],
        inequalities: [x[0] - 1.0],
      },
      [1.0, 1.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      [1.0, 1.0],
      equality_count=1,
      inequality_count=1,
      constraint_tolerance=feasibility_tolerance,
      max_evaluations=budget,
      target_value=1.0e-6,
    )
    if result.evaluations != state.evaluations {
      fail("NLopt-derived COBYLA callback count disagrees with its solution")
    }
    (
      "\{Repr(result.termination)}",
      None,
      Some(result.violation),
      Some(result.x),
      Some(result.value),
      Some(result.feasible),
    )
  } catch {
    error => ("Error", Some("\{Repr(error)}"), None, None, None, None)
  }
  let json : Json = {
    "algorithm": "nlopt_ln_cobyla",
    "initial_step": [1.0, 1.0],
    "bound_handling": "native",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "subproblem_evaluations": Json::null(),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "reported_violation": optional_json(outcome.2),
    "reported_x": optional_json(outcome.3),
    "reported_value": optional_json(outcome.4),
    "reported_feasible": optional_json(outcome.5),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.1 is Some(_))
}

///|
fn isres_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let outcome : (String, String?, Double?, Array[Double]?, Double?, Bool?) = try {
    let result = @nlopt4m.isres(
      x => {
        value: state.record(x),
        equalities: [x[1] - 0.25],
        inequalities: [x[0] - 1.0],
      },
      [1.0, 1.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      seed=42UL,
      constraint_tolerance=feasibility_tolerance,
      max_evaluations=budget,
    )
    if result.evaluations != state.evaluations {
      fail("ISRES-style callback count disagrees with its solution")
    }
    (
      "\{Repr(result.termination)}",
      None,
      Some(result.violation),
      Some(result.x),
      Some(result.value),
      Some(result.feasible),
    )
  } catch {
    error => ("Error", Some("\{Repr(error)}"), None, None, None, None)
  }
  let json : Json = {
    "algorithm": "isres",
    "bound_handling": "native",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "subproblem_evaluations": Json::null(),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "best_violation": optional_json(outcome.2),
    "reported_x": optional_json(outcome.3),
    "reported_value": optional_json(outcome.4),
    "reported_feasible": optional_json(outcome.5),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.1 is Some(_))
}

///|
fn nlopt_auglag_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let mut best_within : Double? = None
  let mut best_x_within : Array[Double]? = None
  let outcome : (String, String?, Double?, Array[Double]?, Double?, Bool?) = try {
    let result = @nlopt4m.nlopt_auglag(
      x => {
        let value = state.record(x)
        if state.evaluations <= budget &&
          feasible(x) &&
          (best_within is None || (best_within is Some(best) && value < best)) {
          best_within = Some(value)
          best_x_within = Some(x.to_owned())
        }
        { value, equalities: [x[1] - 0.25], inequalities: [x[0] - 1.0], }
      },
      [1.0, 1.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      equality_count=1,
      inequality_count=1,
      constraint_tolerance=feasibility_tolerance,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      max_evaluations=budget,
      target_value=1.0e-6,
    )
    if result.evaluations != state.evaluations {
      fail("NLopt-derived AUGLAG callback count disagrees with its solution")
    }
    (
      "\{Repr(result.termination)}",
      None,
      Some(result.penalty),
      Some(result.x),
      Some(result.value),
      Some(result.feasible),
    )
  } catch {
    error => ("Error", Some("\{Repr(error)}"), None, None, None, None)
  }
  let json : Json = {
    "algorithm": "nlopt_auglag",
    "local_optimizer": "nlopt_nelder_mead",
    "local_xtol_rel": 0.05,
    "bound_handling": "native",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "best_within_budget": optional_json(best_within),
    "best_x_within_budget": optional_json(best_x_within),
    "reported_penalty": optional_json(outcome.2),
    "reported_x": optional_json(outcome.3),
    "reported_value": optional_json(outcome.4),
    "reported_feasible": optional_json(outcome.5),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.1 is Some(_))
}

///|
fn nlopt_isres_run() -> (Json, Bool) {
  let state : LocalMeasurements = {
    evaluations: 0,
    hit: None,
    best: None,
    best_x: None,
  }
  let outcome : (String, String?, Double?, Array[Double]?, Double?, Bool?) = try {
    let result = @nlopt4m.nlopt_gn_isres(
      x => {
        value: state.record(x),
        equalities: [x[1] - 0.25],
        inequalities: [x[0] - 1.0],
      },
      [1.0, 1.0],
      [-2.0, -2.0],
      [2.0, 2.0],
      seed=42UL,
      constraint_tolerance=feasibility_tolerance,
      max_evaluations=budget,
      target_value=1.0e-6,
    )
    if result.evaluations != state.evaluations {
      fail("NLopt-derived ISRES callback count disagrees with its solution")
    }
    (
      "\{Repr(result.termination)}",
      None,
      Some(result.penalty),
      Some(result.x),
      Some(result.value),
      Some(result.feasible),
    )
  } catch {
    error => ("Error", Some("\{Repr(error)}"), None, None, None, None)
  }
  let json : Json = {
    "algorithm": "nlopt_gn_isres",
    "bound_handling": "native",
    "evaluations": @json.to_json(state.evaluations),
    "combined_objective_constraint_calls": @json.to_json(state.evaluations),
    "subproblem_evaluations": Json::null(),
    "hit_evaluation": optional_json(state.hit),
    "hit_within_budget": @json.to_json(state.hit is Some(hit) && hit <= budget),
    "best_value": optional_json(state.best),
    "best_x": optional_json(state.best_x),
    "reported_penalty": optional_json(outcome.2),
    "reported_x": optional_json(outcome.3),
    "reported_value": optional_json(outcome.4),
    "reported_feasible": optional_json(outcome.5),
    "termination": @json.to_json(outcome.0),
    "error": optional_json(outcome.1),
  }
  (json, outcome.1 is Some(_))
}
