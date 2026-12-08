///|
test "principal-axis curvature uses samples on both sides" {
  let samples : Array[PraxisSample] = [
    { coordinate: -1.0, value: 1.0, },
    { coordinate: 0.0, value: 0.0, },
    { coordinate: 1.0, value: 1.0, },
  ]
  assert_true(praxis_curvature(samples[:], 0.0, 0.0) is Some(2.0))
  assert_true(praxis_curvature(samples[:], 1.0, 1.0) is None)
}

///|
test "principal-axis update preserves orthogonal curvature directions" {
  let root = 0.5.sqrt()
  let run : ValueSearch = {
    objective: _ => 0.0,
    max_evaluations: 100,
    target_value: None,
    best: [0.0, 0.0],
    best_value: 0.0,
    evaluations: 1,
    observer: None,
    cancelled: false,
  }
  let state : PraxisState = {
    run,
    domain: UnboundedDomain,
    axes: [0, 1],
    x: [0.0, 0.0],
    value: 0.0,
    directions: [[root, root], [root, -root]],
    curvature: [2.0, 8.0],
    tolerance: 1.0e-8,
    step: 1.0,
    iterations: 0,
  }
  state.update_axes()
  assert_true(
    @linalg.dot(state.directions[0][:], state.directions[1][:]).abs() < 1.0e-12,
  )
  let smaller = state.curvature[0].min(state.curvature[1])
  let larger = state.curvature[0].max(state.curvature[1])
  assert_true((larger / smaller - 4.0).abs() < 1.0e-10)
}
