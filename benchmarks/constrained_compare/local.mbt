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
        state.evaluations += 1
        let value = objective(x)
        if feasible(x) && value.is_finite() {
          if state.best is None || (state.best is Some(best) && value < best) {
            state.best = Some(value)
            state.best_x = Some(x.to_owned())
          }
          if state.hit is None && value <= target_value {
            state.hit = Some(state.evaluations)
          }
        }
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
