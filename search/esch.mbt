///|
priv struct EschIndividual {
  x : Array[Double]
  value : Double
}

///|
fn esch_fraction(random : PopulationRandom) -> Double {
  let angle = (2.0 * random.double() - 1.0) * @math.atan(5.0)
  (0.5 + 0.1 * @math.tan(angle)).clamp(min=0.0, max=1.0)
}

///|
fn esch_coordinate(
  random : PopulationRandom,
  low : Double,
  high : Double,
  width : Double,
) -> Double {
  (low + width * esch_fraction(random)).clamp(min=low, max=high)
}

///|
/// A bounded ESCH-style evolutionary search with single-point recombination,
/// Cauchy-distributed coordinate replacement and elitist parent selection.
/// The user-supplied initial point is evaluated first. All evaluations,
/// including partially initialized populations and generations, count against
/// one strict budget.
///
/// Mutation replaces each coordinate independently with probability 0.1.
/// Sampling uses a truncated Cauchy distribution centered in the box. This
/// independent variant does not reproduce NLopt's random stream or exact
/// distribution, mutation counts, and stopping rules.
///
/// ```mbt check
/// test {
///   let result = @search.esch(
///     x => x[0] * x[0],
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-4,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn esch(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  population_size~ : Int32 = 40,
  offspring_size~ : Int32 = 60,
  max_generations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> GlobalSolution raise {
  validate_search_limits(max_generations, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let n = widths.length()
  if population_size < 2 ||
    offspring_size < 1 ||
    population_size > 2147483647 - offspring_size ||
    population_size + offspring_size > 2147483647 / n {
    raise OptimizeError::InvalidInput("invalid ESCH population size")
  }
  let random = population_rng(seed, false)
  let start = initial.to_owned()
  let value = value_only(objective, start[:])
  let run : ValueSearch = {
    objective,
    max_evaluations,
    target_value,
    best: start.copy(),
    best_value: value,
    evaluations: 1,
    observer,
    cancelled: false,
  }
  run.observe(start[:], value)
  let population : Array[EschIndividual] = [{ x: start, value, }]
  if run.stop() is Some(reason) {
    return global_result(run, 0, seed, [start], widths[:], reason)
  }
  if widths.all(width => width == 0.0) {
    return global_result(run, 0, seed, [start], widths[:], Stagnated)
  }
  for _ in 1..<population_size {
    let x = lo.mapi((i, low) => esch_coordinate(random, low, hi[i], widths[i]))
    let trial_value = run.evaluate(x)
    population.push({ x, value: trial_value, })
    if run.stop() is Some(reason) {
      let points = population.map(item => item.x)
      return global_result(run, 0, seed, points[:], widths[:], reason)
    }
  }
  for generation in 0..<max_generations {
    let candidates = population.copy()
    for _ in 0..<offspring_size {
      let first = population[random.int(limit=population_size)].x
      let second = population[random.int(limit=population_size)].x
      let cross = random.int(limit=n)
      let x = [
        for i in 0..<n => {
          if widths[i] > 0.0 && random.double() < 0.1 {
            esch_coordinate(random, lo[i], hi[i], widths[i])
          } else if i < cross {
            first[i]
          } else {
            second[i]
          }
        }
      ]
      let trial_value = run.evaluate(x)
      candidates.push({ x, value: trial_value, })
      if run.stop() is Some(reason) {
        let points = candidates.map(item => item.x)
        return global_result(
          run,
          generation,
          seed,
          points[:],
          widths[:],
          reason,
        )
      }
    }
    candidates.sort_by((a, b) => a.value.compare(b.value))
    population.clear()
    population.append(candidates[:population_size])
  }
  let points = population.map(item => item.x)
  global_result(run, max_generations, seed, points[:], widths[:], MaxIterations)
}
