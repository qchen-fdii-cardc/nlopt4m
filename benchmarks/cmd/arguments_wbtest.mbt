///|
test "noise command line validates distribution and level" {
  assert_true(noise_options([]) is None)
  let noise = noise_options([
    "--noise", "gaussian", "--noise-level", "0.5", "--noise-seed", "17",
  ]).unwrap()
  assert_true(noise.distribution is Gaussian)
  assert_eq(noise.standard_deviation, 0.5)
  assert_eq(noise.seed, 17UL)
  for
    args in [
      ["--noise", "gaussian"],
      ["--noise", "unknown", "--noise-level", "1"],
      ["--noise-level", "1"],
      ["--noise", "uniform", "--noise-level", "-1"],
      ["--noise", "laplace", "--noise-level"],
      ["--noise", "uniform", "--noise", "uniform", "--noise-level", "1"],
    ] {
    try noise_options(args[:]) catch {
      _ => ()
    } noraise {
      _ => fail("expected invalid noise arguments")
    }
  }
}
