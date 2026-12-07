///|
#derive(FromJson)
priv struct StartInput {
  problem : String
  seed : Json
  dimension : Int32
  initialization : String
  x : Array[Double]
}

///|
#derive(FromJson)
priv struct LocalHistory {
  evaluation : Int32
  seconds : Double
  best_value : Double
}

///|
#derive(FromJson)
priv struct ReferenceTarget {
  target_value : Double
  evaluation : Int32
  seconds : Double
}

///|
#derive(FromJson)
priv struct TargetOutcome {
  target_value : Double
  local_hit : Bool
  reference_hit : Bool
  local_cost_evaluations : Int32
  reference_cost_evaluations : Int32
  local_cost_seconds : Double
  reference_cost_seconds : Double
}

///|
#derive(FromJson)
priv struct LocalRunInput {
  problem : String
  algorithm : String
  seed : String
  dimension : Int32
  budget : Int32
  evaluations : Int32
  gradient_calls : Int32
  derivative_mode : String
  initialization : String
  reference_value : Double
  target_value : Double
  best_value : Double?
  best_x : Array[Double]?
  hit_evaluation : Int32?
  hit_seconds : Double?
  seconds : Double
  termination : String
  error : String?
  transformation : Json?
  noise : Json?
  noise_stream_seed : Json?
  noise_draws : Int32
  validation_evaluations : Int32
  observed_best : Json?
  recommendation : Json?
  history : Array[LocalHistory]
}

///|
#derive(FromJson)
priv struct LocalInput {
  schema_version : Int32
  implementation : String
  start : StartInput
  run : LocalRunInput
}

///|
#derive(FromJson)
priv struct ReferenceInput {
  schema_version : Int32
  problem : String
  algorithm : String
  runtime_version : String
  seed : Json
  initialization : String
  dimension : Int32
  budget : Int32
  target_value : Double
  scoring_bounds : Array[Double]
  solver_bounds : Array[Double]?
  initial_step : Double?
  vector_storage : Int32?
  initial : Array[Double]
  phase : String
  result : Int32
  evaluations : Int32
  nlopt_evaluations : Int32
  gradient_calls : Int32
  hit_evaluation : Int32?
  hit_seconds : Double?
  hit_within_budget : Bool
  target_hits : Array[ReferenceTarget]?
  within_budget_evaluations : Int32
  within_budget_seconds : Double
  best_within_budget : Double?
  best_x_within_budget : Array[Double]?
  seconds : Double
}
