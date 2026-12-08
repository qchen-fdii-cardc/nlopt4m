///|
test "COBYLA initial vertices and improving swaps match pinned C" {
  let initial = @nlopt_cobyla.initial_simplex(
    [-1.0, -0.75],
    [-1.0, -2.0],
    [2.0, 1.0],
    [0.5, 0.25],
    0.0,
    [0.0, 0.0],
  )
  let simplex = @nlopt_cobyla.Simplex(initial)
  let first = simplex.record_initial_sample([1.75, 0.0])
  assert_eq(first, Some([-0.5, -1.5]))
  let second = simplex.record_initial_sample([0.75, 0.0])
  assert_eq(second, Some([-0.5, -1.0]))
  assert_eq(simplex.record_initial_sample([0.5625, 0.0]), None)
  let (pole, edges, inverse, samples) = simplex.state()
  assert_eq(pole, [-0.5, -1.0])
  assert_eq(edges, [[-0.5, -0.5], [0.0, -0.5]])
  assert_eq(inverse, [[-2.0, 0.0], [2.0, -2.0]])
  assert_eq(samples, [[1.75, 0.0], [0.75, 0.0], [0.5625, 0.0]])
  let model = @nlopt_cobyla.linear_model(inverse, [[1.75], [0.75], [0.5625]])
  assert_eq(model.objective_direction, [2.0, 0.375])
}

///|
test "COBYLA initial simplex restores rejected vertices" {
  let initial = @nlopt_cobyla.initial_simplex(
    [1.0, 0.5],
    [-1.0, -2.0],
    [2.0, 1.0],
    [0.5, 0.25],
    0.0,
    [0.0, 0.0],
  )
  let simplex = @nlopt_cobyla.Simplex(initial)
  assert_eq(simplex.record_initial_sample([3.5625, 0.0]), Some([1.5, 1.0]))
  assert_eq(simplex.record_initial_sample([4.5625, 0.0]), Some([1.0, 1.5]))
  assert_eq(simplex.record_initial_sample([5.25, 0.0]), None)
  let (pole, _, _, _) = simplex.state()
  assert_eq(pole, [1.0, 1.0])
}

///|
test "COBYLA merit pole and vertex updates preserve simplex inverse" {
  let initial = @nlopt_cobyla.initial_simplex(
    [1.0, 0.5],
    [-1.0, -2.0],
    [2.0, 1.0],
    [0.5, 0.25],
    0.0,
    [0.0, 0.0],
  )
  let simplex = @nlopt_cobyla.Simplex(initial)
  ignore(simplex.record_initial_sample([0.0, 2.0]))
  ignore(simplex.record_initial_sample([1.0, 0.0]))
  ignore(simplex.record_initial_sample([3.0, 0.0]))
  assert_true(simplex.select_best(1.0))
  let (pole, edges, inverse, samples) = simplex.state()
  assert_eq(pole, [1.5, 1.0])
  assert_eq(edges, [[-0.5, 0.0], [-0.5, 0.5]])
  assert_eq(inverse, [[-2.0, -2.0], [0.0, 2.0]])
  assert_eq(samples, [[0.0, 2.0], [3.0, 0.0], [1.0, 0.0]])
  simplex.replace_vertex(1, [0.25, -0.5], [2.0, 0.0])
  let (_, new_edges, new_inverse, new_samples) = simplex.state()
  assert_eq(new_edges, [[-0.5, 0.0], [0.25, -0.5]])
  assert_eq(new_inverse, [[-2.0, -1.0], [0.0, -2.0]])
  assert_eq(new_samples[1], [2.0, 0.0])
  try simplex.replace_vertex(1, [1.0, 0.0], [2.0, 0.0]) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected singular simplex update")
  }
  let (_, final_edges, final_inverse, final_samples) = simplex.state()
  assert_eq(final_edges, new_edges)
  assert_eq(final_inverse, new_inverse)
  assert_eq(final_samples, new_samples)
}

///|
test "COBYLA breaks zero-penalty objective ties by constraint violation" {
  let initial = @nlopt_cobyla.initial_simplex(
    [0.0],
    [-2.0],
    [2.0],
    [1.0],
    0.0,
    [0.0],
  )
  let simplex = @nlopt_cobyla.Simplex(initial)
  ignore(simplex.record_initial_sample([3.0, 1.0]))
  ignore(simplex.record_initial_sample([3.0, 0.0]))
  assert_true(simplex.select_best(0.0))
  let (pole, _, _, _) = simplex.state()
  assert_eq(pole, [1.0])
  assert_false(simplex.select_best(0.0))
}
