///|
test "COBYLA geometry repair uses the reference random stream and bounds" {
  let initial = @nlopt_cobyla.initial_simplex([0.0], [0.0], [2.0], [1.0], 0.0, [
    0.0,
  ])
  let simplex = @nlopt_cobyla.Simplex(initial)
  ignore(simplex.record_initial_sample([0.0, 0.0]))
  ignore(simplex.record_initial_sample([1.0, 0.0]))
  let geometry = simplex.geometry(0.1)
  let model = @nlopt_cobyla.linear_model([[1.0]], [[1.0], [0.0]])
  let seed = Ref(1U)
  let repair = simplex.repair_step(
    model,
    geometry,
    0.1,
    0.0,
    [0.0],
    [2.0],
    seed,
  )
  assert_eq(repair.vertex, 0)
  assert_true((repair.displacement[0] - 0.013218284436901631).abs() < 1.0e-15)
  assert_eq(seed.val, 1103527590U)
}
