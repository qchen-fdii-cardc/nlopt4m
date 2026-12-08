///|
test "BOBYQA alternative move rejects damaged interpolation geometry" {
  let model : @nlopt_bobyqa.AlternativeModel = {
    points: [[0.0, 0.0, -1.0]],
    point: [0.0],
    bmat: [[0.0, 1.0, 1.0, 0.0]],
    zmat: [[0.0, 0.0, 0.0]],
    lower: [-2.0],
    upper: [2.0],
    best: 0,
    replacement: 1,
    radius: 1.0,
  }
  try @nlopt_bobyqa.alternative_move(model) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected duplicate interpolation point error")
  }
  let invalid : @nlopt_bobyqa.AlternativeModel = { ..model, best: 1, }
  try @nlopt_bobyqa.alternative_move(invalid) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected replacement-index error")
  }
}
