///|
test "NLopt Sobol table and skip match pinned reference" {
  let cases : Array[(Int32, Bool, UInt32)] = [
    (1, false, 3954714117U),
    (2, false, 4061691461U),
    (13, true, 1949427973U),
    (1111, false, 2530769797U),
    (1111, true, 745569157U),
  ]
  for (dimension, skip, expected) in cases {
    guard @rng.nlopt_sobol(dimension) is Some(sequence) else {
      fail("valid Sobol dimension rejected")
    }
    if skip {
      sequence.skip_initial((10 * dimension + 4).reinterpret_as_uint())
    }
    let random = @rng.nlopt_mt19937(42UL)
    let mut hash : UInt32 = 2166136261U
    for _ in 0..<80 {
      for value in sequence.next(random) {
        let bits = (value * 4294967296.0).to_uint()
        hash = (hash ^ bits) * 16777619U
      }
    }
    assert_eq(hash, expected)
  }
  assert_true(@rng.nlopt_sobol(0) is None)
  assert_true(@rng.nlopt_sobol(1112) is None)
}
