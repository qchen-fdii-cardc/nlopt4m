///|
test "BOBYQA quadratic update rejects inconsistent trial displacement" {
  let state : @nlopt_bobyqa.LagrangeModel = {
    points: [[0.0, 1.0, -1.0]],
    point: [0.0],
    bmat: [[0.0, 0.5, -0.5, 0.2]],
    zmat: [[-2.0, 1.0, 1.0]],
    best: 0,
  }
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: state,
    values: [0.0, 1.0, 1.0],
    gradient: [0.0],
    hessian: [2.0],
    implicit_hessian: [0.0, 0.0, 0.0],
  }
  let terms = @nlopt_bobyqa.lagrange_values(state, [0.25])
  try
    @nlopt_bobyqa.update_quadratic_model(
      model,
      terms,
      [0.25],
      [0.5],
      0.25,
      1,
      1.0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inconsistent trial error")
  }
}
