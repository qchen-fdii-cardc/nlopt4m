///|
test "CRS reflection and mutation stay bounded and move away from the trial" {
  let population = [[0.25], [0.75]]
  let random = population_rng(12UL, false)
  let reflected = crs_reflection(population[:], 0, [0.0], [1.0], [1.0], random)
  assert_eq(reflected, [0.0])
  let mutated = crs_mutation([0.25], [0.75], [0.0], [1.0], random)
  assert_true(mutated[0] >= 0.0 && mutated[0] <= 0.25)
}
