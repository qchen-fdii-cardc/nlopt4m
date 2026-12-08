// Adapted from NLopt 2.11.0 src/algs/isres/isres.c.
// The MIT license notice is reproduced in nlopt_nelder_mead.mbt and
// THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived ISRES search stopped.
#derive(Debug, Eq)
pub(all) enum NloptIsresTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
}

///|
/// Best point selected by an NLopt-derived ISRES search. `penalty` is the
/// squared raw constraint violation, or zero when the point is feasible
/// within the requested tolerance. This selection need not be the point
/// with the smallest penalty when no feasible point has been found.
#derive(Debug)
pub(all) struct NloptIsresSolution {
  x : Array[Double]
  value : Double
  penalty : Double
  feasible : Bool
  generations : Int32
  evaluations : Int32
  termination : NloptIsresTermination
}

///|
/// NLopt 2.11.0-derived `NLOPT_GN_ISRES`, separate from `isres`.
/// The callback uses nlopt4m's `g(x) >= 0` inequality convention. A common
/// constraint tolerance applies to every equality and inequality unless
/// per-constraint tolerances are supplied; their lengths must match the
/// callback results, which is checked after the first callback. The low 32
/// bits of `seed` initialize a private NLopt MT19937 stream.
/// `max_generations` is an additional nlopt4m limit. Time limits and
/// cancellation are not supported. A fully fixed box calls the combined
/// callback once and reports `FixedDomain` without applying stopping limits.
/// Function tolerance must hold for both objective and selected penalty.
/// Coordinate tolerance uses weighted L1 differences; fixed-axis elimination
/// follows NLopt's use of the first weights. Per-coordinate absolute
/// tolerances cannot be combined with a nonzero common absolute tolerance.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_isres(
///     x => { value: x[0] * x[0], equalities: [], inequalities: [], },
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     max_evaluations=100,
///   )
///   assert_true(result.value <= 0.64)
/// }
/// ```
pub fn nlopt_gn_isres(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64,
  population_size~ : Int32 = 0,
  constraint_tolerance~ : Double = 0.0,
  max_generations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  equality_tolerances? : Array[Double],
  inequality_tolerances? : Array[Double],
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  step_weights? : Array[Double],
) -> NloptIsresSolution raise {
  validate_search_limits(max_generations, max_evaluations, target_value)
  if !constraint_tolerance.is_finite() || constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid ISRES constraint tolerance")
  }
  if (
      equality_tolerances is Some(values) &&
      values.any(value => !value.is_finite() || value < 0.0)
    ) ||
    (
      inequality_tolerances is Some(values) &&
      values.any(value => !value.is_finite() || value < 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid ISRES constraint tolerances")
  }
  nlopt_validate_tolerances(
    initial.length(),
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    step_weights,
    "ISRES",
  )
  let equality_tolerances = equality_tolerances.map(values => values.copy())
  let inequality_tolerances = inequality_tolerances.map(values => values.copy())
  let absolute_step_tolerances = absolute_step_tolerances.map(values => {
    values.copy()
  })
  let step_weights = step_weights.map(values => values.copy())
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  let n = axes.length()
  if population_size < 0 || n >= 107374181 {
    raise OptimizeError::InvalidInput("invalid ISRES population size")
  }
  let size = if population_size == 0 { 20 * (n + 1) } else { population_size }
  if n > 0 && size > 2147483647 / n {
    raise OptimizeError::InvalidInput("invalid ISRES population size")
  }
  let random = @rng.nlopt_mt19937(seed)
  let points : Array[Array[Double]] = []
  let sigmas : Array[Array[Double]] = []
  let root_n = n.to_double().sqrt()
  if n > 0 {
    for _ in 0..<size {
      let point = initial.to_owned()
      let sigma = Array::make(widths.length(), 0.0)
      for axis in axes {
        sigma[axis] = widths[axis] / root_n
        point[axis] = random.uniform(lower=lo[axis], upper=hi[axis])
      }
      points.push(point)
      sigmas.push(sigma)
    }
    points[0] = initial.to_owned()
  } else {
    points.push(initial.to_owned())
  }
  let values = Array::make(points.length(), 0.0)
  let penalties = Array::make(points.length(), 0.0)
  let mut best = initial.to_owned()
  let mut best_value = 0.0
  let mut best_penalty = 0.0
  let mut best_inequality_penalty = 0.0
  let mut best_feasible = false
  let mut found = false
  let mut counts : (Int32, Int32)? = None
  let mut generations = 0
  let mut evaluations = 0
  let mut termination : NloptIsresTermination = IterationLimit
  let mut stopped = false
  for ;; {
    let mut all_feasible = true
    for k in 0..<points.length() {
      let (state, _) = checked_value_constraints(
        objective,
        points[k][:],
        constraint_tolerance,
        counts,
      )
      if (
          equality_tolerances is Some(values) &&
          values.length() != state.equalities.length()
        ) ||
        (
          inequality_tolerances is Some(values) &&
          values.length() != state.inequalities.length()
        ) {
        raise OptimizeError::InvalidInput(
          "ISRES constraint tolerance counts must match callback results",
        )
      }
      counts = Some((state.equalities.length(), state.inequalities.length()))
      evaluations += 1
      let mut feasible = true
      let mut penalty = 0.0
      for i, g in state.inequalities {
        let tolerance = match inequality_tolerances {
          Some(values) => values[i]
          None => constraint_tolerance
        }
        if g < -tolerance {
          feasible = false
        }
        let violation = (-g).max(0.0)
        penalty += violation * violation
      }
      let inequality_penalty = penalty
      for i, h in state.equalities {
        let tolerance = match equality_tolerances {
          Some(values) => values[i]
          None => constraint_tolerance
        }
        if h.abs() > tolerance {
          feasible = false
        }
        penalty += h * h
      }
      if !penalty.is_finite() {
        raise OptimizeError::NumericalFailure(
          "ISRES constraint penalty overflow",
        )
      }
      if n == 0 {
        best = points[k].copy()
        best_value = state.value
        best_penalty = if feasible { 0.0 } else { penalty }
        best_feasible = feasible
        termination = FixedDomain
        stopped = true
        break
      }
      values[k] = state.value
      penalties[k] = penalty
      if penalty > 0.0 {
        all_feasible = false
      }
      let candidate_penalty = if feasible { 0.0 } else { penalty }
      if !found ||
        (
          (penalty <= best_penalty || feasible) &&
          (state.value <= best_value || best_inequality_penalty > 0.0) &&
          (candidate_penalty != best_penalty || state.value != best_value)
        ) {
        if target_value is Some(target) && state.value < target && feasible {
          termination = StopValue
          stopped = true
        } else if found &&
          nlopt_stop_function(
            state.value,
            best_value,
            target_value,
            value_tolerance,
          ) &&
          nlopt_stop_function(
            candidate_penalty, best_penalty, target_value, value_tolerance,
          ) {
          termination = FunctionTolerance
          stopped = true
        } else if found &&
          nlopt_stop_coordinates(
            points[k][:],
            best[:],
            axes[:],
            step_tolerance,
            absolute_step_tolerances,
            step_weights,
          ) {
          termination = ParameterTolerance
          stopped = true
        }
        best = points[k].copy()
        best_value = state.value
        best_penalty = candidate_penalty
        best_inequality_penalty = if feasible {
          0.0
        } else {
          inequality_penalty
        }
        best_feasible = feasible
        found = true
        if stopped {
          break
        }
      }
      if evaluations >= max_evaluations {
        termination = EvaluationLimit
        stopped = true
        break
      }
    }
    if stopped || generations >= max_generations {
      break
    }
    let rank = [ for i in 0..<size => i ]
    if all_feasible {
      rank.sort_by((a, b) => values[a].compare(values[b]))
    } else {
      for _ in 0..<size {
        let mut swapped = false
        for j in 0..<(size - 1) {
          let u = random.uniform(lower=0.0, upper=1.0)
          let a = rank[j]
          let b = rank[j + 1]
          let out_of_order = if u < 0.45 ||
            (penalties[a] == 0.0 && penalties[b] == 0.0) {
            values[a] > values[b]
          } else {
            penalties[a] > penalties[b]
          }
          if out_of_order {
            rank[j] = b
            rank[j + 1] = a
            swapped = true
          }
        }
        if !swapped {
          break
        }
      }
    }
    let survivors = (size - 1) / 7 + 1
    let taup = 1.0 / (2.0 * n.to_double()).sqrt()
    let tau = 1.0 / (2.0 * root_n).sqrt()
    for k in survivors..<size {
      let common = taup * random.normal()
      let destination = rank[k]
      let source = rank[k % survivors]
      for axis in axes {
        let maximum = widths[axis] / root_n
        let sigma = (sigmas[source][axis] *
        @math.exp(common + tau * random.normal())).min(maximum)
        if !sigma.is_finite() {
          raise OptimizeError::NumericalFailure("ISRES mutation scale overflow")
        }
        let mut point = 0.0
        for ;; {
          point = points[source][axis] + sigma * random.normal()
          if !point.is_finite() {
            raise OptimizeError::NumericalFailure("ISRES mutation overflow")
          }
          if point >= lo[axis] && point <= hi[axis] {
            break
          }
        }
        points[destination][axis] = point
        sigmas[destination][axis] = sigmas[source][axis] +
          0.2 * (sigma - sigmas[source][axis])
      }
    }
    let first = points[0].copy()
    for k in 0..<survivors {
      let common = taup * random.normal()
      let index = rank[k]
      for axis in axes {
        let old = points[index][axis]
        if k + 1 < survivors {
          points[index][axis] += 0.85 * (first[axis] - points[k + 1][axis])
        }
        if k + 1 == survivors ||
          points[index][axis] < lo[axis] ||
          points[index][axis] > hi[axis] {
          let maximum = widths[axis] / root_n
          let previous_sigma = sigmas[index][axis]
          let sigma = (previous_sigma *
          @math.exp(common + tau * random.normal())).min(maximum)
          if !sigma.is_finite() {
            raise OptimizeError::NumericalFailure(
              "ISRES mutation scale overflow",
            )
          }
          let mut point = 0.0
          for ;; {
            point = old + sigma * random.normal()
            if !point.is_finite() {
              raise OptimizeError::NumericalFailure("ISRES mutation overflow")
            }
            if point >= lo[axis] && point <= hi[axis] {
              break
            }
          }
          points[index][axis] = point
          sigmas[index][axis] = previous_sigma + 0.2 * (sigma - previous_sigma)
        }
      }
    }
    generations += 1
  }
  {
    x: best,
    value: best_value,
    penalty: best_penalty,
    feasible: best_feasible,
    generations,
    evaluations,
    termination,
  }
}
