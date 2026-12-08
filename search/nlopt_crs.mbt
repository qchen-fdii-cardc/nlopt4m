// Adapted from NLopt 2.11.0 src/algs/crs/crs.c.
// The MIT license notice is reproduced in nlopt_nelder_mead.mbt and
// THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived controlled random search stopped.
#derive(Debug, Eq)
pub(all) enum NloptCrsTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
}

///|
/// Best population member returned by an NLopt-derived CRS search.
#derive(Debug)
pub(all) struct NloptCrsSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  termination : NloptCrsTermination
}

///|
fn nlopt_crs_best(values : ArrayView[Double]) -> Int32 {
  let mut best = 0
  for i in 1..<values.length() {
    if values[i] < values[best] {
      best = i
    }
  }
  best
}

///|
fn nlopt_crs_worst(values : ArrayView[Double]) -> Int32 {
  let mut worst = 0
  for i in 1..<values.length() {
    if values[i] >= values[worst] {
      worst = i
    }
  }
  worst
}

///|
fn nlopt_crs_trial(
  population : ArrayView[Array[Double]],
  best : Int32,
  axes : ArrayView[Int32],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  random : @rng.NloptMt19937,
) -> Array[Double] {
  let n = axes.length()
  let point = population[best].copy()
  let mut reflected = random.int(limit=n)
  let mut remaining = population.length() - 1
  let mut selected = n
  let mut free = remaining - selected
  let mut index = if best == 0 { 1 } else { 0 }
  while selected > 1 {
    let mut probability = free.to_double() / remaining.to_double()
    let v = random.uniform(lower=0.0, upper=1.0)
    while probability > v {
      index += 1
      if index == best {
        index += 1
      }
      free -= 1
      remaining -= 1
      probability = probability * free.to_double() / remaining.to_double()
    }
    for axis in axes {
      if reflected == 0 {
        point[axis] -= population[index][axis] * (0.5 * n.to_double())
      } else {
        point[axis] += population[index][axis]
      }
    }
    reflected -= 1
    index += 1
    if index == best {
      index += 1
    }
    remaining -= 1
    selected -= 1
  }
  index += random.int(limit=remaining)
  if index == best {
    index += 1
  }
  for axis in axes {
    if reflected == 0 {
      point[axis] -= population[index][axis] * (0.5 * n.to_double())
    } else {
      point[axis] += population[index][axis]
    }
    point[axis] = (point[axis] * (2.0 / n.to_double())).clamp(
      min=lower[axis],
      max=upper[axis],
    )
  }
  point
}

///|
/// NLopt 2.11.0-derived `NLOPT_GN_CRS2_LM`, separate from `crs2_lm`.
/// The low 32 bits of `seed` initialize a private NLopt MT19937 stream.
/// `max_iterations` limits accepted population replacements and is an
/// nlopt4m extension. NLopt can exceed `max_evaluations` when an accepted
/// trial does not trigger another stop. Function and weighted coordinate
/// tolerances use NLopt's stopping tests, checked when the population best
/// strictly improves. `absolute_step_tolerances` supplies per-coordinate
/// tolerances and cannot be combined with a nonzero common absolute tolerance.
/// Function tolerance takes priority over coordinate tolerance; when either
/// stops on reaching the evaluation limit, the limit takes priority.
/// With fixed coordinates, weights
/// follow NLopt's dimension elimination and use the first weights rather than
/// removing those for fixed axes. Time limits and cancellation are unsupported.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_crs2_lm(
///     x => x[0] * x[0],
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
pub fn nlopt_gn_crs2_lm(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64,
  population_size~ : Int32 = 0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  step_weights? : Array[Double],
) -> NloptCrsSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  nlopt_validate_tolerances(
    initial.length(),
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    step_weights,
    "CRS",
  )
  let absolute_step_tolerances = absolute_step_tolerances.map(values => {
    values.copy()
  })
  let step_weights = step_weights.map(values => values.copy())
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  let n = axes.length()
  if n >= 214748364 || population_size < 0 {
    raise OptimizeError::InvalidInput("invalid CRS population size")
  }
  let size = if population_size == 0 { 10 * (n + 1) } else { population_size }
  if n > 0 && size <= n {
    raise OptimizeError::InvalidInput(
      "CRS population must contain at least dimension + 1 points",
    )
  }
  let random = @rng.nlopt_mt19937(seed)
  let population = [initial.to_owned()]
  let values = [value_only(objective, initial)]
  let mut evaluations = 1
  let mut iterations = 0
  let mut best = 0
  let mut result_x = population[0].copy()
  let mut result_value = values[0]
  let mut termination : NloptCrsTermination = FixedDomain
  if n > 0 {
    if target_value is Some(target) && values[0] < target {
      termination = StopValue
    } else if evaluations >= max_evaluations {
      termination = EvaluationLimit
    } else {
      for i in 1..<size {
        let point = initial.to_owned()
        for axis in axes {
          point[axis] = random.uniform(lower=lo[axis], upper=hi[axis])
        }
        let value = value_only(objective, point[:])
        population.push(point)
        values.push(value)
        evaluations += 1
        if value < values[best] {
          best = i
          result_x = point.copy()
          result_value = value
        }
        if target_value is Some(target) && value < target {
          termination = StopValue
          break
        }
        if evaluations >= max_evaluations {
          termination = EvaluationLimit
          break
        }
      }
      if population.length() == size && termination is FixedDomain {
        termination = IterationLimit
        for ;; {
          if iterations >= max_iterations {
            break
          }
          let worst = nlopt_crs_worst(values[:])
          let previous_best = values[best]
          let mut trial = nlopt_crs_trial(
            population[:],
            best,
            axes[:],
            lo[:],
            hi[:],
            random,
          )
          let mut mutation = true
          let mut accepted = false
          for ;; {
            let value = value_only(objective, trial[:])
            evaluations += 1
            if value < values[worst] {
              population[worst] = trial
              values[worst] = value
              accepted = true
              break
            }
            if evaluations >= max_evaluations {
              termination = EvaluationLimit
              break
            }
            if mutation {
              for axis in axes {
                let w = random.uniform(lower=0.0, upper=1.0)
                trial[axis] = (population[best][axis] * (1.0 + w) -
                w * trial[axis]).clamp(min=lo[axis], max=hi[axis])
              }
              mutation = false
            } else {
              trial = nlopt_crs_trial(
                population[:],
                best,
                axes[:],
                lo[:],
                hi[:],
                random,
              )
              mutation = true
            }
          }
          if !accepted {
            break
          }
          iterations += 1
          best = nlopt_crs_best(values[:])
          if values[best] < previous_best {
            if target_value is Some(target) && values[best] < target {
              termination = StopValue
            } else if nlopt_stop_function(
                values[best],
                previous_best,
                target_value,
                value_tolerance,
              ) {
              termination = FunctionTolerance
            } else if nlopt_stop_coordinates(
                population[best][:],
                result_x[:],
                axes[:],
                step_tolerance,
                absolute_step_tolerances,
                step_weights,
              ) {
              termination = ParameterTolerance
            }
            result_x = population[best].copy()
            result_value = values[best]
            if termination is StopValue ||
              termination is FunctionTolerance ||
              termination is ParameterTolerance {
              if evaluations >= max_evaluations {
                termination = EvaluationLimit
              }
              break
            }
          }
        }
      }
    }
  }
  { x: result_x, value: result_value, iterations, evaluations, termination, }
}
