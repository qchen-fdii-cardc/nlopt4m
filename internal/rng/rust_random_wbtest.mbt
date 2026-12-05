///|
test "bounded Rust sampling handles the rare correction draw" {
  let rng = rust_chacha8(0UL)
  rng.block[0] = 0x55555555U
  rng.block[1] = 0xffffffffU
  rng.index = 0
  assert_eq(rng.int(limit=3), 1)
  assert_eq(rng.index, 2)
}
