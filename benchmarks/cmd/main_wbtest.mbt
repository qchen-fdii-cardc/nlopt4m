///|
test "benchmark suite selection preserves smoke and exposes full catalog" {
  let smoke = select_problems(false)
  let full = select_problems(true)
  assert_eq(smoke.length(), 6)
  assert_eq(full, @benchmarks.catalog())
  assert_eq(full.length(), 35)
  assert_true(smoke.all(problem => full.contains(problem)))
}

///|
test "start records preserve the actual dimension and full seed" {
  let record = start_record(Booth, 18446744073709551615UL, 4, true)
  let text = record.stringify()
  assert_true(text.contains("\"problem\":\"booth\""))
  assert_true(text.contains("\"seed\":18446744073709551615"))
  assert_true(text.contains("\"dimension\":2"))
  assert_true(text.contains("\"initialization\":\"reference-chacha8\""))
}
