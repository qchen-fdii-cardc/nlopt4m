///|
fn crs_bounded_move(
  base : Double,
  delta : Double,
  lower : Double,
  upper : Double,
) -> Double {
  if delta > upper - base {
    upper
  } else if delta < lower - base {
    lower
  } else {
    (base + delta).clamp(min=lower, max=upper)
  }
}

///|
fn crs_reflection(
  population : ArrayView[Array[Double]],
  best : Int32,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  widths : ArrayView[Double],
  random : PopulationRandom,
) -> Array[Double] {
  let dimension = widths.length()
  let available = [ for i in 0..<population.length() if i != best => i ]
  for i in 0..<dimension {
    let j = i + random.int(limit=available.length() - i)
    let temp = available[i]
    available[i] = available[j]
    available[j] = temp
  }
  let reflected = population[available[dimension - 1]]
  [
    for k in 0..<dimension => {
      if widths[k] == 0.0 {
        lower[k]
      } else {
        let mut fraction = (population[best][k] - lower[k]) /
          widths[k] /
          dimension.to_double()
        for i in 0..<(dimension - 1) {
          fraction += (population[available[i]][k] - lower[k]) /
            widths[k] /
            dimension.to_double()
        }
        let center = (lower[k] + widths[k] * fraction.clamp(min=0.0, max=1.0)).clamp(
          min=lower[k],
          max=upper[k],
        )
        crs_bounded_move(center, center - reflected[k], lower[k], upper[k])
      }
    }
  ]
}

///|
fn crs_mutation(
  best : ArrayView[Double],
  trial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  random : PopulationRandom,
) -> Array[Double] {
  [
    for i in 0..<best.length() => {
      crs_bounded_move(
        best[i],
        random.double() * (best[i] - trial[i]),
        lower[i],
        upper[i],
      )
    }
  ]
}

///|
/// Controlled random search with local mutation on a finite box. The initial
/// point is included in a seeded population; the default population size is
/// `10 * (dimension + 1)`. Each generation replaces
/// one worst point with a better reflected or locally mutated trial.
///
/// The returned best includes interrupted initialization and trials. The
/// evaluation limit is strict, and fixed coordinates are allowed. The seed
/// controls nlopt4m's generator, not NLopt's random stream.
///
/// ```mbt check
/// test {
///   let result = @search.crs2_lm(
///     x => x[0] * x[0],
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn crs2_lm(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  population_size~ : Int32 = 0,
  max_generations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> GlobalSolution raise {
  validate_search_limits(max_generations, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let n = widths.length()
  if n >= 214748364 || population_size < 0 {
    raise OptimizeError::InvalidInput("invalid CRS population size")
  }
  let size = if population_size == 0 { 10 * (n + 1) } else { population_size }
  if size <= n {
    raise OptimizeError::InvalidInput(
      "CRS population must contain at least dimension + 1 points",
    )
  }
  let random = population_rng(seed, false)
  let population = sample_population(
    random,
    lo[:],
    hi[:],
    widths[:],
    size,
    None,
  )
  population[0] = initial.to_owned()
  let first = value_only(objective, population[0][:])
  let run : ValueSearch = {
    objective,
    max_evaluations,
    target_value,
    best: population[0].copy(),
    best_value: first,
    evaluations: 1,
    observer,
    cancelled: false,
  }
  run.observe(population[0][:], first)
  let values = [first]
  if run.stop() is Some(reason) {
    return global_result(run, 0, seed, population[:1], widths[:], reason)
  }
  for i in 1..<size {
    values.push(run.evaluate(population[i]))
    if run.stop() is Some(reason) {
      return global_result(run, 0, seed, population[:i + 1], widths[:], reason)
    }
  }
  if max_generations == 0 {
    return global_result(run, 0, seed, population[:], widths[:], MaxIterations)
  }
  if widths.all(width => width == 0.0) {
    return global_result(run, 0, seed, population[:], widths[:], Stagnated)
  }
  for generation in 0..<max_generations {
    let mut best = 0
    let mut worst = 0
    for i in 1..<size {
      if values[i] < values[best] {
        best = i
      }
      if values[i] > values[worst] {
        worst = i
      }
    }
    for ;; {
      let trial = crs_reflection(
        population[:],
        best,
        lo[:],
        hi[:],
        widths[:],
        random,
      )
      let value = run.evaluate(trial)
      if value < values[worst] {
        population[worst] = trial
        values[worst] = value
        if run.stop() is Some(reason) {
          return global_result(
            run,
            generation + 1,
            seed,
            population[:],
            widths[:],
            reason,
          )
        }
        break
      }
      if run.stop() is Some(reason) {
        return global_result(
          run,
          generation,
          seed,
          population[:],
          widths[:],
          reason,
        )
      }
      let mutation = crs_mutation(
        population[best][:],
        trial[:],
        lo[:],
        hi[:],
        random,
      )
      let mutated_value = run.evaluate(mutation)
      if mutated_value < values[worst] {
        population[worst] = mutation
        values[worst] = mutated_value
        if run.stop() is Some(reason) {
          return global_result(
            run,
            generation + 1,
            seed,
            population[:],
            widths[:],
            reason,
          )
        }
        break
      }
      if run.stop() is Some(reason) {
        return global_result(
          run,
          generation,
          seed,
          population[:],
          widths[:],
          reason,
        )
      }
    }
  }
  global_result(
    run,
    max_generations,
    seed,
    population[:],
    widths[:],
    MaxIterations,
  )
}
