///|
let csv_header : String = "problem,algorithm,seed,dimension,evaluations,hit_evaluation,seconds,record_json"

///|
fn csv_record(record : @benchmarks.RunRecord, json : Json) -> String {
  let hit = match record.hit_evaluation {
    Some(value) => value.to_string()
    None => ""
  }
  let encoded = json.stringify().replace_all(old="\"", new="\"\"")
  "\{record.problem.id()},\{record.algorithm.id()},\{record.seed},\{record.dimension},\{record.evaluations},\{hit},\{record.seconds},\"\{encoded}\""
}
