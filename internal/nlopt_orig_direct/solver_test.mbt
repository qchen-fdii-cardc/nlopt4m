///|
test "original DIRECT unconstrained selected pinned C paths" {
  for locally_biased in [false, true] {
    let trace : Array[Array[Double]] = []
    let solution = @nlopt_orig_direct.minimize(
      x => {
        trace.push(x.to_owned())
        (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
      },
      [-1.0, 0.0],
      [1.0, 2.0],
      locally_biased~,
      max_evaluations=20,
      max_iterations=100,
    )
    assert_true(solution.stop is EvaluationLimit)
    assert_eq(solution.evaluations, if locally_biased { 23 } else { 29 })
    assert_true((solution.x[0] - 0.22222222222222232).abs() < 1.0e-12)
    assert_true((solution.x[1] - 0.70370370370370372).abs() < 1.0e-12)
    assert_eq(trace.length(), solution.evaluations)
    let first = [[0.0, 1.0], [2.0 / 3.0, 1.0], [-2.0 / 3.0, 1.0]]
    for i in 0..<first.length() {
      assert_true((trace[i][0] - first[i][0]).abs() < 1.0e-12)
      assert_true((trace[i][1] - first[i][1]).abs() < 1.0e-12)
    }
  }
}

///|
test "original DIRECT unconstrained budgets match pinned C" {
  let budgets = [1, 5, 10, 50, 100, 200]
  for locally_biased in [false, true] {
    let evaluations = if locally_biased {
      [11, 11, 11, 55, 103, 211]
    } else {
      [11, 11, 11, 53, 113, 231]
    }
    let best_x = if locally_biased {
      [
        0.0, 0.0, 0.0, 0.19753086419753085, 0.20027434842249647, 0.19996951684194464,
      ]
    } else {
      [
        0.0, 0.0, 0.0, 0.19753086419753085, 0.19753086419753085, 0.19996951684194464,
      ]
    }

    let best_y = if locally_biased {
      [
        0.77777777777777779, 0.77777777777777779, 0.77777777777777779, 0.70370370370370372,
        0.70004572473708271, 0.70001185456146586,
      ]
    } else {
      [
        0.77777777777777779, 0.77777777777777779, 0.77777777777777779, 0.70370370370370372,
        0.70096021947873799, 0.70004572473708271,
      ]
    }
    for i in 0..<budgets.length() {
      let solution = @nlopt_orig_direct.minimize(
        x => (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7),
        [-1.0, 0.0],
        [1.0, 2.0],
        locally_biased~,
        max_evaluations=budgets[i],
        max_iterations=100,
      )
      assert_eq(solution.evaluations, evaluations[i])
      assert_true((solution.x[0] - best_x[i]).abs() < 1.0e-12)
      assert_true((solution.x[1] - best_y[i]).abs() < 1.0e-12)
    }
  }
}

///|
test "original DIRECT plateau ties match pinned C" {
  for locally_biased in [false, true] {
    let trace : Array[Array[Double]] = []
    let solution = @nlopt_orig_direct.minimize(
      x => {
        trace.push(x.to_owned())
        1.0
      },
      [-1.0, 0.0],
      [1.0, 2.0],
      locally_biased~,
      max_evaluations=80,
      max_iterations=100,
    )
    assert_eq(solution.evaluations, 81)
    assert_eq(solution.x, [0.0, 1.0])
    assert_true((trace[80][0] + 8.0 / 9.0).abs() < 1.0e-12)
    assert_true((trace[80][1] - 7.0 / 9.0).abs() < 1.0e-12)
  }
}
