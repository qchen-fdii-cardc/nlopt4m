///|
test "benchmark timing and hit history are monotonic" {
  let record = @benchmarks.run(Sphere, Bfgs, 42UL, dimension=2)
  assert_true(record.seconds.is_finite() && record.seconds >= 0.0)
  assert_true(record.hit_seconds is Some(t) && t >= 0.0 && t <= record.seconds)
  for i in 0..<record.history.length() {
    let entry = record.history[i]
    assert_true(entry.seconds >= 0.0 && entry.seconds <= record.seconds)
    if i > 0 {
      assert_true(entry.seconds >= record.history[i - 1].seconds)
    }
  }
}
