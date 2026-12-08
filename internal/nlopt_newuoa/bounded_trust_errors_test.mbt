///|
test "NEWUOA bounded trust region rejects invalid or overflowing bounds" {
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [[0.0]],
    center: [0.0],
    gradient: [1.0],
    hessian: [1.0],
    implicit_hessian: [0.0],
  }
  try
    @nlopt_newuoa.bounded_trust_region(model, 1.0, [0.0], [1.0], [-1.0])
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid bounds")
  }
  try
    @nlopt_newuoa.bounded_trust_region(model, 1.0, [-1.0e308], [1.0e308], [
      1.0e308,
    ])
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected bound arithmetic overflow")
  }
}
