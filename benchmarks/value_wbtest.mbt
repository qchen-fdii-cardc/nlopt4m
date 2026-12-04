///|
test "value-only catalog evaluation agrees with gradient evaluation" {
  for problem in catalog() {
    let (n, lo, hi) = problem_parameters(problem, 4)
    for fraction in [0.2, 0.5, 0.8] {
      let x = [
        for i in 0..<n => lo + (hi - lo) * (fraction + 0.001 * i.to_double())
      ]
      let expected = objective(problem, x[:]).0
      let actual = objective_value(problem, x[:])
      assert_true((actual - expected).abs() <= 1.0e-12 * (1.0 + expected.abs()))
    }
  }
}
