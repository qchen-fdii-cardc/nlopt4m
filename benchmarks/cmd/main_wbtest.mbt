///|
test "benchmark suite selection preserves smoke and exposes full catalog" {
  let smoke = select_problems(false)
  let full = select_problems(true)
  assert_eq(smoke.length(), 6)
  assert_eq(full, @benchmarks.catalog())
  assert_eq(full.length(), 35)
  assert_true(smoke.all(problem => full.contains(problem)))
}
