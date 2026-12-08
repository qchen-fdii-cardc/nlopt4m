///|
fn bounded_trace_sample(x : ArrayView[Double]) -> Array[Double] {
  let original_y = x[1] * 0.5
  let value = (x[0] - 0.25) * (x[0] - 0.25) +
    3.0 * (original_y + 0.5) * (original_y + 0.5)
  [x[0] + 1.0, 2.0 - x[0], x[1] + 4.0, 2.0 - x[1], value, 0.0]
}

///|
fn bounded_trace_model(
  simplex : @nlopt_cobyla.Simplex,
) -> @nlopt_cobyla.LinearModel raise {
  let (_, _, inverse, samples) = simplex.state()
  @nlopt_cobyla.linear_model(
    inverse,
    [
      for row in samples => row[:row.length() - 1].to_owned()
    ],
  )
}

///|
test "COBYLA simplex update predicts the next pinned C trial" {
  let initial = @nlopt_cobyla.initial_simplex(
    [1.0, 0.5],
    [-1.0, -2.0],
    [2.0, 1.0],
    [0.5, 0.25],
    0.0,
    [0.0, 0.0],
  )
  let simplex = @nlopt_cobyla.Simplex(initial)
  let first = simplex.record_initial_sample(bounded_trace_sample(initial.point))
  guard first is Some(first) else { fail("missing first vertex") }
  let second = simplex.record_initial_sample(bounded_trace_sample(first))
  guard second is Some(second) else { fail("missing second vertex") }
  assert_eq(simplex.record_initial_sample(bounded_trace_sample(second)), None)
  let model = bounded_trace_model(simplex)
  let step = @nlopt_cobyla.trust_region_step(
    model.gradients,
    model.rhs,
    model.objective_direction,
    0.5,
  )
  let (pole, _, _, samples) = simplex.state()
  let candidate = [pole[0] + step.step[0], pole[1] + step.step[1]]
  let candidate_values = bounded_trace_sample(candidate)
  let reduction = samples[2][4] - candidate_values[4]
  let geometry = simplex.geometry(0.5)
  let vertex = simplex.replacement_vertex(step.step, reduction, 0.5, geometry)
  guard vertex is Some(vertex) else { fail("missing replacement vertex") }
  simplex.replace_vertex(vertex, step.step, candidate_values)
  assert_true(simplex.select_best(0.0))
  let model = bounded_trace_model(simplex)
  let next = @nlopt_cobyla.trust_region_step(
    model.gradients,
    model.rhs,
    model.objective_direction,
    0.5,
  )
  let (pole, _, _, _) = simplex.state()
  assert_true((pole[0] + next.step[0] - 0.41126595299973506).abs() < 1.0e-12)
  assert_true(
    (0.5 * (pole[1] + next.step[1]) - 0.098811811588013998).abs() < 1.0e-12,
  )
}
