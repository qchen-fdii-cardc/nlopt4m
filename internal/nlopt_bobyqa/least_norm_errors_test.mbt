///|
test "BOBYQA least-norm safeguard rejects invalid state" {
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
  try @nlopt_bobyqa.least_norm_update(model, [-1.0], [1.0], 3) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid counter error")
  }
  let overflow : @nlopt_bobyqa.QuadraticModel = {
    ..model,
    gradient: [1.0e200],
  }
  try @nlopt_bobyqa.least_norm_update(overflow, [-1.0], [1.0], 0) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected projected-gradient overflow")
  }
}
