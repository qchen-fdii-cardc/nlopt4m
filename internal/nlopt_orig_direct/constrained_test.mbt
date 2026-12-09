///|
test "original DIRECT feasibility matches pinned constrained reference" {
  for locally_biased in [false, true] {
    let result = @nlopt_orig_direct.minimize_with_feasibility(
      x => {
        ((x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7), x[0] >= 0.5)
      },
      [-1.0, 0.0],
      [1.0, 2.0],
      locally_biased~,
      max_evaluations=20,
      max_iterations=2000,
    )
    assert_true(result.feasible)
    assert_true(result.stop is EvaluationLimit)
    assert_eq(result.evaluations, 23)
    assert_true(
      (result.x[0] -
      (if locally_biased { 0.59259259259259256 } else { 0.66666666666666652 })).abs() <
      1.0e-12,
    )
    assert_true((result.x[1] - 0.77777777777777779).abs() < 1.0e-12)
  }
}

///|
test "original DIRECT negative multi-constraint reference budgets" {
  let budgets = [1, 20, 50, 100]
  let evaluations = [[7, 23, 75, 131], [7, 23, 51, 111]]
  let second_calls = [[3, 7, 26, 41], [3, 11, 27, 57]]
  let xs = [
    [
      0.66666666666666652, 0.66666666666666652, 0.51851851851851816, 0.51028806584362107,
    ],
    [
      0.66666666666666652, 0.59259259259259256, 0.55967078189300401, 0.51028806584362107,
    ],
  ]
  let ys = [
    [1.0, 0.77777777777777779, 0.77777777777777779, 0.70370370370370372],
    [1.0, 0.77777777777777779, 0.70370370370370372, 0.70370370370370372],
  ]
  for algorithm in 0..<2 {
    for b in 0..<budgets.length() {
      let second = Ref(0)
      let result = @nlopt_orig_direct.minimize_with_feasibility(
        x => {
          let value = (x[0] - 0.2) * (x[0] - 0.2) +
            (x[1] - 0.7) * (x[1] - 0.7) -
            2.0
          let feasible = if x[0] < 0.5 {
            false
          } else {
            second.val += 1
            x[1] <= 1.0
          }
          (value, feasible)
        },
        [-1.0, 0.0],
        [1.0, 2.0],
        locally_biased=algorithm == 1,
        max_evaluations=budgets[b],
        max_iterations=2000,
      )
      assert_eq(result.evaluations, evaluations[algorithm][b])
      assert_eq(second.val, second_calls[algorithm][b])
      assert_true((result.x[0] - xs[algorithm][b]).abs() < 1.0e-12)
      assert_true((result.x[1] - ys[algorithm][b]).abs() < 1.0e-12)
      assert_true(result.feasible && result.stop is EvaluationLimit)
    }
  }
}
