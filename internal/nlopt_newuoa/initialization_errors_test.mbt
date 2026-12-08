///|
test "NEWUOA initialization rejects invalid input and objective" {
  try @nlopt_newuoa.initialize([0.0, 0.0], 3, 1.0, None, None, _ => 0.0) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid interpolation count")
  }
  try
    @nlopt_newuoa.initialize([0.0, 0.0], 5, 1.0, Some([-1.0, -1.0]), None, _ => {
      0.0
    })
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incomplete bounds")
  }
  try
    @nlopt_newuoa.initialize([0.0, 0.0], 5, 1.0, None, None, _ => 0.0 / 0.0)
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected nonfinite objective failure")
  }
}
