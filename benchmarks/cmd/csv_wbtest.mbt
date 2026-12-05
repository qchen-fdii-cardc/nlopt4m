///|
test "CSV rows use canonical identifiers and escape embedded JSON" {
  let record = @benchmarks.run(Sphere, Bfgs, 42UL, dimension=2)
  let row = csv_record(record, @json.to_json(record))
  assert_true(row.has_prefix("sphere,bfgs,42,2,"))
  let start = row.find("\"").unwrap()
  let json = row[start + 1:row.length() - 1]
    .to_owned()
    .replace_all(old="\"\"", new="\"")
  let decoded = @json.parse(json)
  assert_true(
    decoded
    is {
      "problem": String("Sphere"),
      "algorithm": String("Bfgs"),
      "dimension": Number(2.0, ..),
      ..
    },
  )
}
