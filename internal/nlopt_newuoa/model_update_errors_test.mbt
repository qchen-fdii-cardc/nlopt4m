///|
test "NEWUOA model replacement rejects malformed input and overflow" {
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [[0.0, 1.0, -1.0]],
    center: [0.0],
    gradient: [0.0],
    hessian: [0.0],
    implicit_hessian: [0.0, 0.0, 0.0],
  }
  let bmat = [[0.0, 0.0, 0.0, 0.0]]
  let zmat = [[1.0, 1.0, 1.0]]
  try
    @nlopt_newuoa.replace_model_point(
      model,
      [0.0, 0.0, 0.0],
      bmat,
      zmat,
      1,
      3,
      [0.0],
      0.0,
      0.0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid replacement index")
  }
  try
    @nlopt_newuoa.replace_model_point(
      model,
      [0.0, 0.0, 0.0],
      bmat,
      [[1.0e200, 1.0, 1.0]],
      1,
      0,
      [0.0],
      0.0,
      1.0e200,
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected update overflow")
  }
}
