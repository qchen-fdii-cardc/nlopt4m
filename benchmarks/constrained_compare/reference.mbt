///|
#derive(FromJson)
priv struct Score {
  feasibility_tolerance : Double
  target_value : Double
  hit_evaluation : Int32?
  best_value : Double?
  best_x : Array[Double]?
  best_within_budget : Double?
  best_x_within_budget : Array[Double]?
}

///|
#derive(FromJson)
priv struct Reference {
  phase : String
  step : String
  result : Int32
  evaluations : Int32
  objective_calls : Int32
  objective_gradients : Int32
  inequality_calls : Int32
  inequality_gradients : Int32
  equality_calls : Int32
  equality_gradients : Int32
  outside_bounds : Int32
  feasible_score : Score
}

///|
fn invalid(message : String) -> Unit raise @benchmarks.BenchmarkError {
  raise @benchmarks.BenchmarkError::InvalidInput(message)
}

///|
fn valid_best(value : Double?, x : Array[Double]?) -> Bool {
  match (value, x) {
    (None, None) => true
    (Some(v), Some(point)) =>
      v.is_finite() &&
      feasible(point[:]) &&
      (objective(point[:]) - v).abs() <= 1.0e-12 * (1.0 + v.abs()) &&
      (objective(point[:]) <= target_value) == (v <= target_value)
    _ => false
  }
}

///|
fn decode_reference(
  row : Json,
  algorithm~ : String = "NLOPT_LD_SLSQP",
) -> Reference raise {
  guard row is Object(fields) &&
    fields.get("algorithm") == Some(@json.to_json(algorithm)) &&
    fields.get("runtime_version") is Some(String("2.11.0")) &&
    fields.get("case") is Some(String("active_constraints")) &&
    fields.get("dimension") == Some(@json.to_json(2)) &&
    fields.get("seed") == Some(@json.to_json(42)) &&
    fields.get("maxeval") == Some(@json.to_json(budget)) &&
    fields.get("maxtime_seconds") == Some(@json.to_json(2)) &&
    fields.get("stopval") == Some(@json.to_json(1.0e-6)) &&
    fields.get("constraint_tolerance") ==
    Some(@json.to_json(feasibility_tolerance)) &&
    fields.get("initial") == Some(@json.to_json([1.0, 1.0])) &&
    fields.get("lower") == Some(@json.to_json([-2.0, -2.0])) &&
    fields.get("upper") == Some(@json.to_json([2.0, 2.0])) &&
    (if algorithm == "NLOPT_AUGLAG" {
      fields.get("local_optimizer") ==
      Some(@json.to_json("NLOPT_LN_NELDERMEAD")) &&
      fields.get("local_xtol_rel") == Some(@json.to_json(0.05)) &&
      fields.get("local_maxeval") == Some(@json.to_json(budget))
    } else {
      fields.get("local_optimizer") is Some(Null)
    }) &&
    fields.get("feasible_score") is Some(Object(score_fields)) else {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "unexpected reference algorithm, version, or experiment settings",
    )
  }
  let score_copy = score_fields.copy()
  for
    key in [
      "hit_evaluation", "best_value", "best_x", "best_within_budget", "best_x_within_budget",
    ] {
    if !score_copy.contains(key) {
      invalid("missing reference score field")
    }
    if score_copy.get(key) is Some(Null) {
      score_copy.remove(key)
    }
  }
  let copy = fields.copy()
  copy["feasible_score"] = Json::object(score_copy)
  let reference : Reference = @json.from_json(Json::object(copy))
  let score = reference.feasible_score
  if score.feasibility_tolerance != feasibility_tolerance ||
    score.target_value != target_value ||
    reference.objective_calls < 0 ||
    reference.evaluations != reference.objective_calls ||
    reference.objective_gradients < 0 ||
    reference.objective_gradients > reference.objective_calls ||
    reference.inequality_calls < 0 ||
    reference.inequality_gradients < 0 ||
    reference.inequality_gradients > reference.inequality_calls ||
    reference.equality_calls < 0 ||
    reference.equality_gradients < 0 ||
    reference.equality_gradients > reference.equality_calls ||
    reference.outside_bounds < 0 ||
    reference.outside_bounds > reference.objective_calls ||
    !((reference.result >= -5 && reference.result <= -1) ||
    (reference.result >= 1 && reference.result <= 6)) ||
    !((reference.phase == "optimize" && reference.step == "optimize") ||
    (
      reference.phase == "setup" &&
      reference.result < 0 &&
      reference.objective_calls == 0 &&
      (
        reference.step == "objective" ||
        reference.step == "lower_bounds" ||
        reference.step == "upper_bounds" ||
        reference.step == "inequality" ||
        reference.step == "equality" ||
        reference.step == "maxeval" ||
        reference.step == "maxtime" ||
        reference.step == "stopval"
      )
    )) ||
    !valid_best(score.best_value, score.best_x) ||
    !valid_best(score.best_within_budget, score.best_x_within_budget) {
    invalid("inconsistent reference outcome or feasible score")
  }
  if reference.objective_calls == 0 && score.best_value is Some(_) {
    invalid("reference has a best point without objective evaluations")
  }
  if reference.objective_calls <= budget &&
    (
      score.best_value != score.best_within_budget ||
      score.best_x != score.best_x_within_budget
    ) {
    invalid("reference budget best disagrees with raw best")
  }
  if score.hit_evaluation is Some(hit) {
    if hit < 1 ||
      hit > reference.objective_calls ||
      !(score.best_value is Some(best) && best <= target_value) ||
      (hit <= budget) !=
      (score.best_within_budget is Some(best) && best <= target_value) {
      invalid("inconsistent reference target hit")
    }
  } else if score.best_value is Some(best) && best <= target_value {
    invalid("missing reference target hit")
  }
  if score.best_within_budget is Some(within) {
    if !(score.best_value is Some(best) && best <= within) {
      invalid("inconsistent reference budget best")
    }
  }
  reference
}
