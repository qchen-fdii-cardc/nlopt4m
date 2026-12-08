///|
test "NEWUOA least-norm safeguard and signed interpolation factors" {
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [[0.0, 1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 1.0, 0.0, -1.0]],
    center: [0.0, 0.0],
    gradient: [20.0, 10.0],
    hessian: [2.0, 3.0, 4.0],
    implicit_hessian: [1.0, 2.0, 3.0, 4.0, 5.0],
  }
  let values = [1.0, 2.0, 3.0, 4.0, 5.0]
  let bmat = [
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  ]
  let zmat = [[1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0]]
  for idz in 1..<=2 {
    let result = @nlopt_newuoa.least_norm_update(
      model, values, bmat, zmat, idz, 0, 2, true, 1.0, 1.0, 0.0,
    )
    assert_true(result.replaced)
    assert_eq(result.rejected_count, 0)
    assert_eq(result.model.gradient, [0.0, 1.0])
    assert_eq(result.model.hessian, [0.0, 0.0, 0.0])
    assert_eq(
      result.model.implicit_hessian,
      if idz == 1 {
        [2.0, 4.0, 2.0, 4.0, 0.0]
      } else {
        [-2.0, 4.0, -2.0, 4.0, 0.0]
      },
    )
  }
  let incremented = @nlopt_newuoa.least_norm_update(
    model, values, bmat, zmat, 1, 0, 1, true, 1.0, 1.0, 0.01,
  )
  assert_false(incremented.replaced)
  assert_eq(incremented.rejected_count, 2)
  let reset = @nlopt_newuoa.least_norm_update(
    model, values, bmat, zmat, 1, 0, 2, true, 1.0, 1.0, 0.0101,
  )
  assert_eq(reset.rejected_count, 0)
  let skipped = @nlopt_newuoa.least_norm_update(
    model, values, bmat, zmat, 1, 0, 2, false, 1.0, 1.0, 0.0,
  )
  assert_eq(skipped.rejected_count, 2)
  let small_gradient = { ..model, gradient: [1.0, 1.0], }
  let reset_by_norm = @nlopt_newuoa.least_norm_update(
    small_gradient, values, bmat, zmat, 1, 0, 2, true, 1.0, 1.0, 0.0,
  )
  assert_eq(reset_by_norm.rejected_count, 0)
  assert_false(reset_by_norm.replaced)
}
