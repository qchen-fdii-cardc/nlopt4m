///|
test "NEWUOA base shift rejects malformed base and overflow" {
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [[0.0, 1.0, -1.0]],
    center: [1.0e200],
    gradient: [0.0],
    hessian: [1.0],
    implicit_hessian: [0.0, 0.0, 0.0],
  }
  let bmat = [[0.0, 0.0, 0.0, 0.0]]
  let zmat = [[1.0, 1.0, 1.0]]
  try @nlopt_newuoa.shift_base(model, [], bmat, zmat, 1) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected malformed base")
  }
  try @nlopt_newuoa.shift_base(model, [0.0], bmat, zmat, 1) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected shift overflow")
  }
  assert_eq(bmat[0][0], 0.0)
}
