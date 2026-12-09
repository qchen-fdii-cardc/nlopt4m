///|
test "original DIRECT three dimensional reference" {
  for locally_biased in [false, true] {
    let objective : (ArrayView[Double]) -> Double raise = x => {
      (x[0] - 0.2) * (x[0] - 0.2) +
      (x[1] - 0.7) * (x[1] - 0.7) +
      (x[2] + 0.3) * (x[2] + 0.3)
    }
    let result = if locally_biased {
      @nlopt4m.nlopt_gn_orig_direct_l(
        objective,
        [-1.0, 0.0, -2.0],
        [1.0, 2.0, 2.0],
        max_evaluations=100,
      )
    } else {
      @nlopt4m.nlopt_gn_orig_direct(
        objective,
        [-1.0, 0.0, -2.0],
        [1.0, 2.0, 2.0],
        max_evaluations=100,
      )
    }
    assert_eq(result.evaluations, 113)
    assert_true((result.x[0] - 0.19753086419753085).abs() < 1.0e-12)
    let y = if locally_biased {
      0.70096021947873799
    } else {
      0.70370370370370372
    }
    assert_true((result.x[1] - y).abs() < 1.0e-12)
    assert_true((result.x[2] + 0.29629629629629628).abs() < 1.0e-12)
  }
}
