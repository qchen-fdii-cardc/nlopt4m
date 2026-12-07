///|
/// A value-only objective and constraint values at one point.
/// Equalities satisfy `h(x) = 0`, inequalities satisfy `g(x) >= 0`.
#derive(Debug)
pub(all) struct ValueConstraints {
  value : Double
  equalities : Array[Double]
  inequalities : Array[Double]
}

///|
/// Best feasible evaluation, or the least-violating one if none is feasible.
/// Violation is the Euclidean norm of constraint residuals beyond tolerance.
#derive(Debug)
pub(all) struct IsresSolution {
  x : Array[Double]
  value : Double
  violation : Double
  feasible : Bool
  generations : Int32
  evaluations : Int32
  seed : UInt64
  termination : SearchTermination
}

///|
/// A completed objective and constraint evaluation in an ISRES search.
#derive(Debug)
pub(all) struct IsresEvent {
  x : Array[Double]
  value : Double
  violation : Double
  best_value : Double
  best_violation : Double
  evaluations : Int32
}

///|
priv struct IsresIndividual {
  x : Array[Double]
  sigma : Array[Double]
  value : Double
  violation : Double
  counts : (Int32, Int32)
}

///|
fn isres_normal(random : PopulationRandom) -> Double {
  let u = (1.0 - random.double()).max(1.0e-16)
  (-2.0 * @math.ln(u)).sqrt() * @math.cos(2.0 * @math.PI * random.double())
}

///|
fn isres_evaluate(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  x : Array[Double],
  sigma : Array[Double],
  tolerance : Double,
  counts : (Int32, Int32)?,
) -> IsresIndividual raise {
  let (state, violation) = checked_value_constraints(
    objective,
    x[:],
    tolerance,
    counts,
  )
  {
    x,
    sigma,
    value: state.value,
    violation,
    counts: (state.equalities.length(), state.inequalities.length()),
  }
}

///|
fn checked_value_constraints(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  x : ArrayView[Double],
  tolerance : Double,
  counts : (Int32, Int32)?,
) -> (ValueConstraints, Double) raise {
  let state = objective(x[:])
  if !state.value.is_finite() ||
    state.equalities.any(v => !v.is_finite()) ||
    state.inequalities.any(v => !v.is_finite()) {
    raise OptimizeError::InvalidEvaluation("non-finite objective or constraint")
  }
  if counts is Some((eq, ineq)) &&
    (state.equalities.length() != eq || state.inequalities.length() != ineq) {
    raise OptimizeError::InvalidEvaluation(
      "constraint counts must remain constant",
    )
  }
  let mut max_residual = 0.0
  for value in state.equalities {
    max_residual = max_residual.max((value.abs() - tolerance).max(0.0))
  }
  for value in state.inequalities {
    max_residual = max_residual.max((-value - tolerance).max(0.0))
  }
  let mut sum = 0.0
  if max_residual > 0.0 {
    for value in state.equalities {
      let r = (value.abs() - tolerance).max(0.0) / max_residual
      sum += r * r
    }
    for value in state.inequalities {
      let r = (-value - tolerance).max(0.0) / max_residual
      sum += r * r
    }
  }
  let violation = max_residual * sum.sqrt()
  if !violation.is_finite() {
    raise OptimizeError::NumericalFailure("constraint violation overflow")
  }
  (
    {
      value: state.value,
      equalities: state.equalities.copy(),
      inequalities: state.inequalities.copy(),
    },
    violation,
  )
}

///|
fn isres_better(candidate : IsresIndividual, best : IsresIndividual) -> Bool {
  constrained_value_better(
    candidate.value,
    candidate.violation,
    best.value,
    best.violation,
  )
}

///|
fn constrained_value_better(
  value : Double,
  violation : Double,
  best_value : Double,
  best_violation : Double,
) -> Bool {
  if violation == 0.0 {
    best_violation > 0.0 || value < best_value
  } else {
    best_violation > 0.0 &&
    (
      violation < best_violation ||
      (violation == best_violation && value < best_value)
    )
  }
}

///|
fn isres_rank(
  population : Array[IsresIndividual],
  random : PopulationRandom,
  probability : Double,
) -> Unit {
  for _ in 0..<population.length() {
    let mut swapped = false
    for i in 0..<(population.length() - 1) {
      let a = population[i]
      let b = population[i + 1]
      let by_value = (a.violation == 0.0 && b.violation == 0.0) ||
        random.double() < probability
      if (if by_value { a.value > b.value } else { a.violation > b.violation }) {
        population[i] = b
        population[i + 1] = a
        swapped = true
      }
    }
    if !swapped {
      break
    }
  }
}

///|
fn isres_result(
  best : IsresIndividual,
  generations : Int32,
  evaluations : Int32,
  seed : UInt64,
  termination : SearchTermination,
) -> IsresSolution {
  {
    x: best.x.copy(),
    value: best.value,
    violation: best.violation,
    feasible: best.violation == 0.0,
    generations,
    evaluations,
    seed,
    termination,
  }
}

///|
priv struct IsresRun {
  objective : (ArrayView[Double]) -> ValueConstraints raise
  tolerance : Double
  target_value : Double?
  max_evaluations : Int32
  observer : ((IsresEvent) -> SearchControl raise)?
  mut best : IsresIndividual
  mut evaluations : Int32
  mut cancelled : Bool
}

///|
fn IsresRun::observe(self : IsresRun, item : IsresIndividual) -> Unit raise {
  if self.observer is Some(observer) {
    if observer({
        x: item.x.copy(),
        value: item.value,
        violation: item.violation,
        best_value: self.best.value,
        best_violation: self.best.violation,
        evaluations: self.evaluations,
      })
      is Stop {
      self.cancelled = true
    }
  }
}

///|
fn IsresRun::evaluate(
  self : IsresRun,
  x : Array[Double],
  sigma : Array[Double],
) -> IsresIndividual raise {
  let item = isres_evaluate(
    self.objective,
    x,
    sigma,
    self.tolerance,
    Some(self.best.counts),
  )
  self.evaluations += 1
  if isres_better(item, self.best) {
    self.best = item
  }
  self.observe(item)
  item
}

///|
fn IsresRun::stop(self : IsresRun) -> SearchTermination? {
  if self.cancelled {
    Some(Cancelled)
  } else if self.best.violation == 0.0 &&
    self.target_value is Some(target) &&
    self.best.value <= target {
    Some(TargetReached)
  } else if self.evaluations >= self.max_evaluations {
    Some(MaxEvaluations)
  } else {
    None
  }
}

///|
/// Minimize on a finite box with ISRES-style stochastic ranking, adaptive
/// log-normal mutation and differential variation. Constraint callbacks
/// return `h(x)=0` and `g(x)>=0`, and their counts must remain constant.
/// A point is feasible when every residual is within `constraint_tolerance`.
///
/// The returned point is the best feasible evaluation, or the least-violating
/// evaluation if none is feasible. A target can only be reached by a feasible
/// point. Evaluations are counted through partial generations; cancellation
/// takes precedence over target and budget. This independent implementation
/// uses a local random stream and does not claim NLopt trajectory equivalence.
/// Mutation scales are normalized to the box and clamped to `[1e-15, 0.5]`.
///
/// ```mbt check
/// test {
///   let result = @search.isres(
///     x => { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], },
///     [0.8],
///     [0.0],
///     [1.0],
///     target_value=0.3,
///     seed=42UL,
///   )
///   assert_true(result.termination is TargetReached)
///   assert_true(result.feasible)
/// }
/// ```
pub fn isres(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  population_size~ : Int32 = 0,
  max_generations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  constraint_tolerance~ : Double = 1.0e-6,
  ranking_probability~ : Double = 0.45,
  target_value? : Double,
  observer? : (IsresEvent) -> SearchControl raise,
) -> IsresSolution raise {
  validate_search_limits(max_generations, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let n = widths.length()
  if n >= 107374181 ||
    population_size < 0 ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 ||
    !ranking_probability.is_finite() ||
    ranking_probability < 0.0 ||
    ranking_probability > 1.0 {
    raise OptimizeError::InvalidInput("invalid ISRES options")
  }
  let size = if population_size == 0 { 20 * (n + 1) } else { population_size }
  if size < 4 || size > 2147483647 / n {
    raise OptimizeError::InvalidInput("invalid ISRES population size")
  }
  let random = population_rng(seed, false)
  let first = isres_evaluate(
    objective,
    initial.to_owned(),
    Array::make(n, 0.1),
    constraint_tolerance,
    None,
  )
  let run : IsresRun = {
    objective,
    tolerance: constraint_tolerance,
    target_value,
    max_evaluations,
    observer,
    best: first,
    evaluations: 1,
    cancelled: false,
  }
  run.observe(first)
  if run.stop() is Some(reason) {
    return isres_result(run.best, 0, run.evaluations, seed, reason)
  }
  if widths.all(width => width == 0.0) {
    return isres_result(run.best, 0, run.evaluations, seed, Stagnated)
  }
  let population = [first]
  for _ in 1..<size {
    let x = lo.mapi((i, low) => {
      (low + random.double() * widths[i]).clamp(min=low, max=hi[i])
    })
    population.push(run.evaluate(x, Array::make(n, 0.1)))
    if run.stop() is Some(reason) {
      return isres_result(run.best, 0, run.evaluations, seed, reason)
    }
  }
  let survivors = (size / 7).max(2)
  let dimension = n.to_double()
  let tau_global = 1.0 / (2.0 * dimension).sqrt()
  let tau_local = 1.0 / (2.0 * dimension.sqrt()).sqrt()
  for generation in 0..<max_generations {
    isres_rank(population, random, ranking_probability)
    let next = population[:survivors].to_owned()
    for k in survivors..<size {
      let parent = population[(k - survivors) % survivors]
      let peer = population[random.int(limit=survivors)]
      let common = tau_global * isres_normal(random)
      let sigma = Array::make(n, 0.0)
      let x = Array::make(n, 0.0)
      for i in 0..<n {
        if widths[i] == 0.0 {
          x[i] = lo[i]
        } else {
          let exponent = (common + tau_local * isres_normal(random)).clamp(
            min=-30.0,
            max=30.0,
          )
          let updated = parent.sigma[i] * @math.exp(exponent)
          sigma[i] = (0.2 * parent.sigma[i] + 0.8 * updated).clamp(
            min=1.0e-15,
            max=0.5,
          )
          let base = (parent.x[i] - lo[i]) / widths[i]
          let peer_fraction = (peer.x[i] - lo[i]) / widths[i]
          let differential = if k < survivors * 2 {
            0.85 * (base - peer_fraction)
          } else {
            0.0
          }
          let fraction = (base + differential + sigma[i] * isres_normal(random)).clamp(
            min=0.0,
            max=1.0,
          )
          x[i] = (lo[i] + widths[i] * fraction).clamp(min=lo[i], max=hi[i])
        }
      }
      next.push(run.evaluate(x, sigma))
      if run.stop() is Some(reason) {
        return isres_result(run.best, generation, run.evaluations, seed, reason)
      }
    }
    population.clear()
    population.append(next)
  }
  isres_result(run.best, max_generations, run.evaluations, seed, MaxIterations)
}
