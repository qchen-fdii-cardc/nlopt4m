///|
let upstream_csv_header : String = "problem,algorithm,seed,dimension,evaluations,hit_evaluation,seconds,record_json"

///|
fn csv_unsigned(text : StringView) -> UInt64 raise BenchmarkError {
  if text.is_empty() || text.any(c => c < '0' || c > '9') {
    raise BenchmarkError::InvalidInput("invalid unsigned CSV value")
  }
  @string.parse_uint64(text) catch {
    _ => raise BenchmarkError::InvalidInput("invalid unsigned CSV value")
  }
}

///|
fn parse_upstream_csv_line(line : StringView) -> ImportedRun raise {
  let fields : Array[StringView] = []
  let mut remaining = line
  for _ in 0..<7 {
    guard remaining.find(",") is Some(index) else {
      raise BenchmarkError::InvalidInput("missing CSV columns")
    }
    fields.push(remaining[:index])
    remaining = remaining[index + 1:]
  }
  if remaining.length() < 2 ||
    remaining[0] != '"' ||
    remaining[remaining.length() - 1] != '"' {
    raise BenchmarkError::InvalidInput("malformed CSV record")
  }
  let json = remaining[1:remaining.length() - 1].replace_all(
    old="\"\"",
    new="\"",
  )
  let imported = parse_upstream_json(json)
  let record = imported.record
  let hit = if fields[5].is_empty() {
    None
  } else {
    Some(csv_unsigned(fields[5]))
  }
  if fields[6].contains("_") {
    raise BenchmarkError::InvalidInput("invalid CSV seconds")
  }
  let seconds = @string.parse_double(fields[6])
  if fields[0] != record.problem.id() ||
    fields[1] != record.algorithm.id() ||
    csv_unsigned(fields[2]) != record.seed ||
    csv_unsigned(fields[3]) != record.dimension.to_uint64() ||
    csv_unsigned(fields[4]) != record.evaluations.to_uint64() ||
    hit != record.hit_evaluation.map(value => value.to_uint64()) ||
    seconds != record.seconds {
    raise BenchmarkError::InvalidInput("inconsistent CSV columns")
  }
  imported
}

///|
/// Decode and validate the upstream CSV format, including its embedded JSON
/// record and redundant columns. Counts must fit `Int32`; seeds retain all
/// 64 bits.
pub fn read_upstream_csv(
  text : StringView,
) -> Array[ImportedRun] raise BenchmarkError {
  let lines = text.split("\n").to_array()
  if lines.is_empty() || lines[0].trim_end(chars="\r") != upstream_csv_header {
    raise BenchmarkError::InvalidInput("unexpected CSV schema")
  }
  let result = []
  for i in 1..<lines.length() {
    let line = lines[i].trim_end(chars="\r")
    if i == lines.length() - 1 && line.is_empty() {
      break
    }
    let record = parse_upstream_csv_line(line) catch {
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
