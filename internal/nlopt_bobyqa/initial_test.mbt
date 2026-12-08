///|
test "BOBYQA adjusts initial point as pinned C does" {
  let adjusted = @nlopt_bobyqa.adjust_initial(
    [0.1, 1.9],
    [0.0, 0.0],
    [2.0, 2.0],
    0.5,
  )
  assert_eq(adjusted.point, [0.5, 1.5])
  assert_eq(adjusted.lower_displacement, [-0.5, -1.5])
  assert_eq(adjusted.upper_displacement, [1.5, 0.5])
  let boundary = @nlopt_bobyqa.adjust_initial(
    [0.0, 2.0],
    [0.0, 0.0],
    [2.0, 2.0],
    0.5,
  )
  assert_eq(boundary.point, [0.0, 2.0])
  assert_eq(boundary.lower_displacement, [0.0, -2.0])
  assert_eq(boundary.upper_displacement, [2.0, 0.0])
}

///|
test "BOBYQA rejects a box narrower than two initial radii" {
  try @nlopt_bobyqa.adjust_initial([0.4], [0.0], [0.8], 0.5) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected narrow bound error")
  }
}
