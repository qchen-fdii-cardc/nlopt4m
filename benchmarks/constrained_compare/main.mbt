///|
fn compare(row : Json) -> (Json, Bool) raise {
  let reference = decode_reference(row)
  let (local_record, local_failed) = local_run()
  let score = reference.feasible_score
  let reference_hit = match score.hit_evaluation {
    Some(hit) => hit <= budget
    None => false
  }
  let reference_failed = reference.result < 0
  (
    {
      "schema_version": 1,
      "problem": "active_constraints",
      "family": "sqp-slsqp",
      "initial": [1.0, 1.0],
      "lower": [-2.0, -2.0],
      "upper": [2.0, 2.0],
      "budget": @json.to_json(budget),
      "feasibility_tolerance": @json.to_json(feasibility_tolerance),
      "target_value": @json.to_json(target_value),
      "reference_hit_within_budget": @json.to_json(reference_hit),
      "reference_failed": @json.to_json(reference_failed),
      "local": local_record,
      "reference": row,
    },
    local_failed || reference_failed,
  )
}

///|
async fn main {
  let args = @env.args()
  if args.length() != 2 {
    invalid("usage: constrained_compare REFERENCE_MATRIX.jsonl")
  }
  let mut selected : Json? = None
  for line in @fs.read_lines(args[1]) {
    let row = @json.parse(line[:], reject_duplicate_keys=true)
    if row
      is {
        "algorithm": String("NLOPT_LD_SLSQP"),
        "case": String("active_constraints"),
        ..
      } {
      if selected is Some(_) {
        invalid("duplicate SLSQP reference row")
      }
      selected = Some(row)
    }
  }
  guard selected is Some(reference) else {
    invalid("missing SLSQP reference row")
    return
  }
  let (record, failed) = compare(reference)
  println(record.stringify())
  if failed {
    fail("constrained comparison recorded a solver failure")
  }
}
