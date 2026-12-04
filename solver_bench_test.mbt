///|
test "BFGS sphere dimension 4" (bench : @bench.T) {
  bench.bench(() => {
    let result = try! @nlopt4m.minimize(
      x => {
        let value = x.fold(init=0.0, (sum, v) => sum + v * v)
        (value, x.map(v => 2.0 * v))
      },
      [3.0, -4.0, 2.0, -1.0],
      algorithm=Bfgs,
    )
    guard result.termination is GradientTolerance && result.value <= 1.0e-6 else {
      abort("BFGS did not reach the sphere target")
    }
    bench.keep(result.value)
  })
}

///|
test "pattern search sphere dimension 4" (bench : @bench.T) {
  bench.bench(() => {
    let result = try! @nlopt4m.pattern_search(
      x => x.fold(init=0.0, (sum, v) => sum + v * v),
      [3.0, -4.0, 2.0, -1.0],
      [-5.0, -5.0, -5.0, -5.0],
      [5.0, 5.0, 5.0, 5.0],
      target_value=1.0e-6,
    )
    guard result.termination is TargetReached else {
      abort("pattern search did not reach the sphere target")
    }
    bench.keep(result.value)
  })
}

///|
test "differential evolution sphere dimension 4" (bench : @bench.T) {
  bench.bench(() => {
    let result = try! @nlopt4m.differential_evolution(
      x => x.fold(init=0.0, (sum, v) => sum + v * v),
      [-5.0, -5.0, -5.0, -5.0],
      [5.0, 5.0, 5.0, 5.0],
      seed=42UL,
      target_value=1.0e-6,
    )
    guard result.termination is TargetReached && result.value <= 1.0e-6 else {
      abort("differential evolution did not reach the sphere target")
    }
    bench.keep(result.value)
  })
}

///|
test "particle swarm sphere dimension 4" (bench : @bench.T) {
  bench.bench(() => {
    let result = try! @nlopt4m.particle_swarm(
      x => x.fold(init=0.0, (sum, v) => sum + v * v),
      [-5.0, -5.0, -5.0, -5.0],
      [5.0, 5.0, 5.0, 5.0],
      seed=42UL,
      target_value=1.0e-6,
    )
    guard result.termination is TargetReached && result.value <= 1.0e-6 else {
      abort("particle swarm did not reach the sphere target")
    }
    bench.keep(result.value)
  })
}
