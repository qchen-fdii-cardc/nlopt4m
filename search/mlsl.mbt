///|
priv struct MlslPoint {
  x : Array[Double]
  value : Double
  mut started : Bool
}

///|
priv suberror MlslStop {
  MlslStop
}

///|
priv struct MlslLocalResult {
  x : Array[Double]
  value : Double
  refined : Bool
}

///|
fn mlsl_local_search(
  run : ValueSearch,
  point : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  budget : Int32,
  gradient_objective : ((ArrayView[Double]) -> (Double, Array[Double]) raise)?,
  gradient_tolerance : Double,
) -> MlslLocalResult raise {
  match gradient_objective {
    None => {
      let result = nelder_mead(
        x => {
          let value = run.evaluate(x.to_owned())
          if run.stop() is Some(_) {
            raise MlslStop
          }
          value
        },
        point,
        lower,
        upper,
        max_evaluations=budget,
        target_value?=run.target_value,
      )
      {
        x: result.x,
        value: result.value,
        refined: result.termination is Stagnated,
      }
    }
    Some(objective) => {
      let result = @bounded.projected_gradient(
        x => {
          let (value, gradient, _) = @support.evaluate(objective, x)
          run.record(x, value)
          if run.stop() is Some(_) {
            raise MlslStop
          }
          (value, gradient)
        },
        point,
        lower,
        upper,
        gradient_tolerance~,
        max_evaluations=budget,
      )
      {
        x: result.x,
        value: result.value,
        refined: result.termination is GradientTolerance,
      }
    }
  }
}

///|
fn mlsl_radius(widths : ArrayView[Double], samples : Int32) -> Double {
  let free = widths.filter(width => width > 0.0)
  let n = free.length()
  let mut log_ball = if n % 2 == 0 { 0.0 } else { @math.ln(2.0) }
  let mut d = if n % 2 == 0 { 2 } else { 3 }
  while d <= n {
    log_ball += @math.ln(2.0 * @math.PI / d.to_double())
    d += 2
  }
  let mut log_geometric_width = 0.0
  for width in free {
    log_geometric_width += @math.ln(width) / n.to_double()
  }
  let count = samples.to_double()
  let factor = @math.ln(2.0 * @math.ln(count) / count) - log_ball
  @math.exp(log_geometric_width + factor / n.to_double())
}

///|
fn mlsl_near(
  a : ArrayView[Double],
  b : ArrayView[Double],
  radius : Double,
) -> Bool {
  if radius == 0.0 {
    return a == b
  }
  if !radius.is_finite() {
    return true
  }
  let mut sum = 0.0
  for i in 0..<a.length() {
    let distance = (a[i] - b[i]).abs()
    if distance > radius {
      return false
    }
    let ratio = distance / radius
    sum += ratio * ratio
    if sum > 1.0 {
      return false
    }
  }
  true
}

///|
fn mlsl_candidate(
  points : ArrayView[MlslPoint],
  minima : ArrayView[MlslPoint],
  candidate : MlslPoint,
  radius : Double,
) -> Bool {
  if candidate.started {
    return false
  }
  for point in points {
    if point.value < candidate.value &&
      mlsl_near(point.x[:], candidate.x[:], radius) {
      return false
    }
  }
  for point in minima {
    if point.value < candidate.value &&
      mlsl_near(point.x[:], candidate.x[:], radius) {
      return false
    }
  }
  true
}

///|
fn mlsl_result(
  run : ValueSearch,
  generations : Int32,
  seed : UInt64,
  points : ArrayView[MlslPoint],
  widths : ArrayView[Double],
  termination : SearchTermination,
) -> GlobalSolution {
  let population = points.map(point => point.x)
  global_result(run, generations, seed, population[:], widths, termination)
}

///|
/// Random multi-level single-linkage search using bounded Nelder-Mead as
/// the subsidiary solver. Each generation samples `samples_per_generation`
/// new points and considers the best 30% of all sampled points. A candidate
/// is skipped if a better sample or completed local minimum lies within the
/// MLSL critical radius (sigma 2). Samples are never minimized twice.
///
/// The radius uses the volume of the original box and Euclidean distances
/// over free coordinates. Fixed coordinates are allowed. A local search
/// stopped by its own budget or iteration limit is not recorded as a
/// completed local minimum. Global evaluation limits, target, observer
/// cancellation and callback errors apply to both sampling and local search.
/// The seed controls nlopt4m's generator, not NLopt's random stream.
///
/// ```mbt check
/// test {
///   let result = @search.mlsl_nelder_mead(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-6,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn mlsl_nelder_mead(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  samples_per_generation~ : Int32 = 4,
  max_generations~ : Int32 = 1000,
  max_evaluations~ : Int32 = 10000,
  local_max_evaluations~ : Int32 = 200,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> GlobalSolution raise {
  mlsl_search(
    objective,
    initial,
    lower,
    upper,
    seed,
    false,
    samples_per_generation,
    max_generations,
    max_evaluations,
    local_max_evaluations,
    None,
    1.0e-6,
    target_value,
    observer,
  )
}

///|
/// Deterministic low-discrepancy MLSL using a Halton sequence and bounded
/// Nelder-Mead. This sequence is not NLopt's Sobol sequence. Fixed coordinates
/// do not consume a sequence dimension, and `GlobalSolution.seed` is zero.
/// Other clustering, stopping, and budget behavior follows `mlsl_nelder_mead`.
///
/// ```mbt check
/// test {
///   let result = @search.mlsl_halton_nelder_mead(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.8],
///     [-1.0],
///     [1.0],
///     target_value=1.0e-6,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn mlsl_halton_nelder_mead(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  samples_per_generation~ : Int32 = 4,
  max_generations~ : Int32 = 1000,
  max_evaluations~ : Int32 = 10000,
  local_max_evaluations~ : Int32 = 200,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> GlobalSolution raise {
  mlsl_search(
    objective,
    initial,
    lower,
    upper,
    0UL,
    true,
    samples_per_generation,
    max_generations,
    max_evaluations,
    local_max_evaluations,
    None,
    1.0e-6,
    target_value,
    observer,
  )
}

///|
/// Seeded random MLSL with bounded projected-gradient local searches.
/// The callback supplies value and gradient for every evaluation, including
/// sampling. The gradient tolerance is a first-order stopping condition,
/// not a certificate of a minimum. NLopt equivalence is not implied.
///
/// ```mbt check
/// test {
///   let result = @search.mlsl_projected_gradient(
///     x => ((x[0] - 0.25) * (x[0] - 0.25), [2.0 * (x[0] - 0.25)]),
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-6,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn mlsl_projected_gradient(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  samples_per_generation~ : Int32 = 4,
  max_generations~ : Int32 = 1000,
  max_evaluations~ : Int32 = 10000,
  local_max_evaluations~ : Int32 = 200,
  gradient_tolerance~ : Double = 1.0e-6,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> GlobalSolution raise {
  mlsl_search(
    x => {
      let (value, _, _) = @support.evaluate(objective, x)
      value
    },
    initial,
    lower,
    upper,
    seed,
    false,
    samples_per_generation,
    max_generations,
    max_evaluations,
    local_max_evaluations,
    Some(objective),
    gradient_tolerance,
    target_value,
    observer,
  )
}

///|
/// Deterministic Halton MLSL with bounded projected-gradient local searches.
/// The callback and gradient tolerance follow `mlsl_projected_gradient`; the
/// sampling sequence and seed semantics follow `mlsl_halton_nelder_mead`.
///
/// ```mbt check
/// test {
///   let result = @search.mlsl_halton_projected_gradient(
///     x => ((x[0] - 0.25) * (x[0] - 0.25), [2.0 * (x[0] - 0.25)]),
///     [0.8],
///     [-1.0],
///     [1.0],
///     target_value=1.0e-6,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn mlsl_halton_projected_gradient(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  samples_per_generation~ : Int32 = 4,
  max_generations~ : Int32 = 1000,
  max_evaluations~ : Int32 = 10000,
  local_max_evaluations~ : Int32 = 200,
  gradient_tolerance~ : Double = 1.0e-6,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> GlobalSolution raise {
  mlsl_search(
    x => {
      let (value, _, _) = @support.evaluate(objective, x)
      value
    },
    initial,
    lower,
    upper,
    0UL,
    true,
    samples_per_generation,
    max_generations,
    max_evaluations,
    local_max_evaluations,
    Some(objective),
    gradient_tolerance,
    target_value,
    observer,
  )
}

///|
fn mlsl_search(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed : UInt64,
  halton : Bool,
  samples_per_generation : Int32,
  max_generations : Int32,
  max_evaluations : Int32,
  local_max_evaluations : Int32,
  gradient_objective : ((ArrayView[Double]) -> (Double, Array[Double]) raise)?,
  gradient_tolerance : Double,
  target_value : Double?,
  observer : ((SearchEvent) -> SearchControl raise)?,
) -> GlobalSolution raise {
  validate_search_limits(max_generations, max_evaluations, target_value)
  if samples_per_generation <= 0 ||
    local_max_evaluations <= 0 ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 {
    raise OptimizeError::InvalidInput("invalid MLSL sampling or local budget")
  }
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let random = population_rng(seed, false)
  let bases = if halton { mlsl_prime_bases(widths[:]) } else { [] }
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
  let points : Array[MlslPoint] = [{ x: start, value, started: false, }]
  let minima : Array[MlslPoint] = []
  if run.stop() is Some(reason) {
    return mlsl_result(run, 0, seed, points[:], widths[:], reason)
  }
  if max_generations == 0 {
    return mlsl_result(run, 0, seed, points[:], widths[:], MaxIterations)
  }
  if widths.all(width => width == 0.0) {
    return mlsl_result(run, 0, seed, points[:], widths[:], Stagnated)
  }
  for generation in 0..<max_generations {
    for _ in 0..<samples_per_generation {
      let x = if halton {
        mlsl_halton_point(points.length(), lo[:], hi[:], widths[:], bases[:])
      } else {
        lo.mapi((i, low) => {
          (low + random.double() * widths[i]).clamp(min=low, max=hi[i])
        })
      }
      let sample_value = run.evaluate(x)
      points.push({ x, value: sample_value, started: false, })
      if run.stop() is Some(reason) {
        return mlsl_result(run, generation, seed, points[:], widths[:], reason)
      }
    }
    let radius = mlsl_radius(widths[:], points.length())
    let order = [ for i in 0..<points.length() => i ]
    order.sort_by((a, b) => {
      let comparison = points[a].value.compare(points[b].value)
      if comparison == 0 {
        a.compare(b)
      } else {
        comparison
      }
    })
    let count = points.length() / 10 * 3 + (points.length() % 10 * 3 + 9) / 10
    for j in 0..<count {
      let point = points[order[j]]
      if !mlsl_candidate(points[:], minima[:], point, radius) {
        continue
      }
      point.started = true
      let remaining = max_evaluations - run.evaluations
      let local_result = mlsl_local_search(
        run,
        point.x[:],
        lo[:],
        hi[:],
        remaining.min(local_max_evaluations),
        gradient_objective,
        gradient_tolerance,
      ) catch {
        MlslStop =>
          match run.stop() {
            Some(reason) =>
              return mlsl_result(
                run,
                generation,
                seed,
                points[:],
                widths[:],
                reason,
              )
            None =>
              raise OptimizeError::NumericalFailure("MLSL stop without reason")
          }
        error => raise error
      }
      if local_result.refined {
        minima.push({
          x: local_result.x,
          value: local_result.value,
          started: true,
        })
      }
    }
  }
  mlsl_result(run, max_generations, seed, points[:], widths[:], MaxIterations)
}
