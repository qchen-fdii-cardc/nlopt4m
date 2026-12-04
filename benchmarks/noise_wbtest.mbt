///|
test "noise samplers replay and have the expected scale" {
  for distribution in [Gaussian, Uniform, Laplace] {
    let options = { distribution, standard_deviation: 2.0, seed: 1UL, }
    let a : NoiseSampler = { options, random: instance_rng(42UL), draws: 0, }
    let b : NoiseSampler = { options, random: instance_rng(42UL), draws: 0, }
    let mut sum = 0.0
    let mut squares = 0.0
    for _ in 0..<30000 {
      let value = a.sample()
      assert_eq(value, b.sample())
      if distribution is Uniform {
        assert_true(value.abs() <= 2.0 * 3.0.sqrt())
      }
      sum += value
      squares += value * value
    }
    assert_eq(a.draws, 30000)
    assert_true((sum / 30000.0).abs() < 0.05)
    assert_true((squares / 30000.0 - 4.0).abs() < 0.2)
  }
}
