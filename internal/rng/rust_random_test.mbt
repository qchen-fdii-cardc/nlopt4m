///|
test "bounded Rust indices match rand 0.9" {
  let rng = @rng.rust_chacha8(42UL)
  let expected = [
    8, 27, 5, 38, 30, 17, 13, 25, 29, 11, 25, 5, 12, 12, 6, 32, 25, 30, 33, 9,
  ]
  for index in expected {
    assert_eq(rng.int(limit=40), index)
  }
}
