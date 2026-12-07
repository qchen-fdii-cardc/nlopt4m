///|
test "stochastic ranking selects objective or violation at probability extremes" {
  let population : Array[IsresIndividual] = [
    { x: [0.0], sigma: [0.1], value: 0.0, violation: 2.0, counts: (0, 1), },
    { x: [1.0], sigma: [0.1], value: 1.0, violation: 0.0, counts: (0, 1), },
  ]
  isres_rank(population, population_rng(0UL, false), 0.0)
  assert_eq(population[0].value, 1.0)
  isres_rank(population, population_rng(0UL, false), 1.0)
  assert_eq(population[0].value, 0.0)
}
