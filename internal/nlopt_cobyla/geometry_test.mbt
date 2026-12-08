///|
test "COBYLA geometry and replacement use the trust-region thresholds" {
  let initial = @nlopt_cobyla.initial_simplex(
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [0.5, 0.5],
    0.0,
    [0.0, 0.0],
  )
  let simplex = @nlopt_cobyla.Simplex(initial)
  ignore(simplex.record_initial_sample([0.0, 0.0]))
  ignore(simplex.record_initial_sample([1.0, 0.0]))
  ignore(simplex.record_initial_sample([1.0, 0.0]))
  let geometry = simplex.geometry(0.5)
  assert_true(geometry.acceptable)
  assert_eq(geometry.sigma, [0.5, 0.5])
  assert_eq(geometry.eta, [0.5, 0.5])
  assert_eq(simplex.replacement_vertex([0.2, 0.2], -1.0, 0.5, geometry), None)
  assert_eq(simplex.replacement_vertex([0.2, 0.2], 1.0, 0.5, geometry), Some(0))
  assert_eq(
    simplex.replacement_vertex([0.0, 1.0], -1.0, 0.5, geometry),
    Some(1),
  )
  assert_false(simplex.geometry(0.1).acceptable)
}

///|
test "COBYLA geometry detects an inaccurate inverse" {
  let initial = @nlopt_cobyla.initial_simplex(
    [0.0],
    [-2.0],
    [2.0],
    [1.0],
    0.0,
    [0.0],
  )
  initial.inverse_diagonal[0] = 0.5
  let simplex = @nlopt_cobyla.Simplex(initial)
  ignore(simplex.record_initial_sample([0.0, 0.0]))
  ignore(simplex.record_initial_sample([1.0, 0.0]))
  try simplex.geometry(1.0) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inaccurate inverse")
  }
}
