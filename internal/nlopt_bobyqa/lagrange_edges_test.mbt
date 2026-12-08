///|
test "BOBYQA Lagrange terms use the full symmetric BMAT block" {
  let model : @nlopt_bobyqa.LagrangeModel = {
    points: [[0.0, 1.0, -1.0]],
    point: [0.0],
    bmat: [[0.0, 0.5, -0.5, 0.2]],
    zmat: [[-2.0, 1.0, 1.0]],
    best: 0,
  }
  let result = @nlopt_bobyqa.lagrange_values(model, [0.25])
  assert_eq(result.weights, [0.875, 0.1875, -0.0625, 0.05])
  assert_eq(result.point_products, [0.0, 0.25, -0.25])
  assert_true((result.beta + 0.014453125).abs() < 1.0e-15)
  assert_eq(result.squared_length, 0.0625)
  let excluded = @nlopt_bobyqa.replacement_candidate(
    model,
    result,
    model.point,
    1.0,
    exclude_best=true,
  )
  assert_true(excluded.index is Some(1))
  assert_false(excluded.unstable)
  let included = @nlopt_bobyqa.replacement_candidate(
    model,
    result,
    model.point,
    1.0,
    exclude_best=false,
  )
  assert_true(included.index is Some(0))
  let broken : @nlopt_bobyqa.LagrangeValues = {
    ..result,
    weights: [1.0, 1.0, 1.0, 0.05],
    beta: -1.0,
  }
  let rescue = @nlopt_bobyqa.replacement_candidate(
    model,
    broken,
    model.point,
    1.0,
    exclude_best=true,
  )
  assert_true(rescue.index is None)
  assert_true(rescue.denominator is None)
  assert_true(rescue.unstable)
  try @nlopt_bobyqa.lagrange_values(model, []) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid step error")
  }
  try @nlopt_bobyqa.lagrange_values(model, [1.0e200]) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected overflow error")
  }
}
