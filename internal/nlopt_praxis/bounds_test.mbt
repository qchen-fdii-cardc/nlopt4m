///|
test "NLopt PRAXIS initial transform agrees with pinned C" {
  for
    (x, lower, upper, expected) in [
      (1.0, -2.0, 2.0, 0.99999999999999989),
      (-0.5, -2.0, 2.0, -0.5),
      (-2.0, -2.0, 2.0, -1.999999999998),
      (2.0, -2.0, 2.0, 1.999999999998),
      (1.0, 0.0, @double.infinity, 1.0),
      (1.0, @double.neg_infinity, 2.0, 1.0),
      (1.0, @double.neg_infinity, @double.infinity, 1.0),
    ] {
    let transformed = @nlopt_praxis.inverse_bound(x, lower, upper)
    let restored = @nlopt_praxis.apply_bound(transformed, lower, upper)
    assert_true((restored - expected).abs() < 1.0e-15)
  }
}

///|
test "NLopt PRAXIS one-sided transforms square either sign" {
  assert_eq(@nlopt_praxis.apply_bound(-2.0, 1.0, @double.infinity), 5.0)
  assert_eq(@nlopt_praxis.apply_bound(-2.0, @double.neg_infinity, 1.0), -3.0)
  assert_eq(@nlopt_praxis.inverse_bound(1.0, 1.0, @double.infinity), 0.0)
  assert_eq(@nlopt_praxis.inverse_bound(1.0, @double.neg_infinity, 1.0), 0.0)
}
