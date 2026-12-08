///|
test "NEWUOA Lagrange values reject invalid indices and overflow" {
  let points = [[0.0, 1.0, -1.0]]
  let center = [0.0]
  let bmat = [[0.0, 0.0, 0.0, 0.0]]
  let zmat = [[1.0, 1.0, 1.0]]
  try
    @nlopt_newuoa.lagrange_values(points, center, bmat, zmat, 1, 3, [0.0])
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid best index")
  }
  try
    @nlopt_newuoa.lagrange_values(points, center, bmat, zmat, 1, 0, [1.0e200])
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected arithmetic overflow")
  }
  try
    @nlopt_newuoa.lagrange_values(
      points,
      center,
      bmat,
      zmat,
      1,
      0,
      [0.0],
      squared_length=-1.0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid squared length")
  }
}
