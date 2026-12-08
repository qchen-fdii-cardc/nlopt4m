///|
test "SLSQP nonnegative least squares matches pinned C states" {
  let matrices = [
    [
      [0.70710678118654746, -1.2247448713915889, 0.0],
      [1.4142135623730951, 0.0, 0.0],
    ],
    [
      [-1.4142135623730951, 0.0, 0.0],
      [-0.70710678118654746, 1.0, 0.70710678118654746],
    ],
    [[-1.0, 0.0, 0.0], [-2.0, 0.0, 0.0]],
  ]
  let expected_x = [
    [0.66666666666666696, 1.6666666666666663],
    [0.5, 0.0],
    [0.0, 0.5],
  ]
  let expected_rhs = [
    [2.8284271247461898, -0.81649658092772626, -0.57735026918962595],
    [-0.70710678118654724, -2.0, -0.70710678118654746],
    [-1.0, 1.0, 0.0],
  ]
  let expected_w = [[0.0, 0.0], [0.0, -2.5], [0.0, 0.0]]
  let norms = [0.57735026918962595, 2.1213203435596424, 1.0]
  let orders = [[1, 0], [0, 1], [1, 0]]
  for case in 0..<3 {
    let columns = if case == 2 {
      [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    } else {
      [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    }
    let rhs = if case == 0 {
      [1.0, 2.0, 2.0]
    } else if case == 1 {
      [1.0, -2.0, 0.0]
    } else {
      [1.0, 1.0, 0.0]
    }
    let result = @nlopt_slsqp.nonnegative_least_squares(columns, rhs)
    assert_true(result.stop is Solved)
    assert_eq(result.passive_count, if case == 0 { 2 } else { 1 })
    assert_eq(result.indices, orders[case])
    assert_true((result.residual_norm - norms[case]).abs() < 1.0e-12)
    for j in 0..<2 {
      assert_true((result.solution[j] - expected_x[case][j]).abs() < 1.0e-12)
      assert_true((result.dual[j] - expected_w[case][j]).abs() < 1.0e-12)
      for i in 0..<3 {
        assert_true(
          (result.matrix[j][i] - matrices[case][j][i]).abs() < 1.0e-12,
        )
      }
    }
    for i in 0..<3 {
      assert_true((result.rhs[i] - expected_rhs[case][i]).abs() < 1.0e-12)
    }
  }
}

///|
test "SLSQP NNLS accepts zero columns and underdetermined systems" {
  let result = @nlopt_slsqp.nonnegative_least_squares(
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    [3.0, 4.0],
  )
  assert_true(result.stop is Solved)
  assert_eq(result.solution, [0.0, 3.0, 4.0])
  assert_eq(result.dual, [0.0, 0.0, 0.0])
  assert_eq(result.indices, [2, 1, 0])
  assert_eq(result.passive_count, 2)
  assert_eq(result.residual_norm, 0.0)
}

///|
test "SLSQP NNLS removes a previously selected column" {
  let result = @nlopt_slsqp.nonnegative_least_squares(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 2.0]],
    [2.0, 1.0, -0.4],
  )
  assert_true(result.stop is Solved)
  assert_true((result.residual_norm - 0.4).abs() < 1.0e-12)
  assert_true((result.solution[0] - 2.0).abs() < 1.0e-12)
  assert_true((result.solution[1] - 1.0).abs() < 1.0e-12)
  assert_eq(result.solution[2], 0.0)
  assert_true((result.dual[2] + 0.8).abs() < 1.0e-12)
  assert_eq(result.indices, [0, 1, 2])
  assert_eq(result.passive_count, 2)
}

///|
test "SLSQP NNLS rejects invalid and overflowing inputs" {
  try @nlopt_slsqp.nonnegative_least_squares([[1.0]], [1.0, 2.0]) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected invalid dimensions")
  }
  try @nlopt_slsqp.nonnegative_least_squares([[1.0e308]], [1.0e308]) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected overflow")
  }
}
