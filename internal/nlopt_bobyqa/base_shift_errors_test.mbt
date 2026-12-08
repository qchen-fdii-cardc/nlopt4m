///|
test "BOBYQA base shift rejects overflow" {
  let state : @nlopt_bobyqa.LagrangeModel = {
    points: [[1.0e200, 1.0, -1.0]],
    point: [1.0e200],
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
  let infinity = 1.0 / 0.0
  try
    @nlopt_bobyqa.shift_model_base(model, [0.0], [1.0e200], [-infinity], [
      infinity,
    ])
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected overflow error")
  }
}
