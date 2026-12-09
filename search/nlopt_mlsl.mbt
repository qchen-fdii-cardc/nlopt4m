// Adapted from NLopt 2.11.0 src/algs/mlsl/mlsl.c and src/api/options.c.
// The MIT license notice is reproduced in nlopt_nelder_mead.mbt and
// THIRD_PARTY_NOTICES.

///|
/// Why an NLopt-derived MLSL search stopped.
#derive(Debug, Eq)
pub(all) enum NloptMlslTermination {
  StopValue
  FixedDomain
  IterationLimit
  EvaluationLimit
}

///|
/// Available NLopt-derived subsidiary solvers for MLSL.
#derive(Debug, Eq)
pub(all) enum NloptMlslLocal {
  NelderMead
  Subplex
  Cobyla
}

///|
/// Best sampled or locally refined point in an NLopt-derived MLSL search.
#derive(Debug)
pub(all) struct NloptMlslSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  local_searches : Int32
  termination : NloptMlslTermination
}

///|
priv struct NloptMlslPoint {
  x : Array[Double]
  value : Double
  mut minimized : Bool
  mut closest_point : Double?
  mut closest_minimum : Double?
}

///|
fn nlopt_mlsl_distance(
  a : ArrayView[Double],
  b : ArrayView[Double],
  axes : ArrayView[Int32],
) -> Double raise OptimizeError {
  let mut result = 0.0
  for axis in axes {
    let delta = a[axis] - b[axis]
    result += delta * delta
  }
  if !result.is_finite() {
    raise OptimizeError::NumericalFailure("MLSL distance overflow")
  }
  result
}

///|
fn nlopt_mlsl_steps(
  x : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> Array[Double] {
  [
    for i in 0..<x.length() => {
      if lower[i] == upper[i] {
        1.0
      } else {
        let mut step = (upper[i] - lower[i]) * 0.25
        if upper[i] - x[i] < step && upper[i] > x[i] {
          step = (upper[i] - x[i]) * 0.75
        }
        if x[i] - lower[i] < step && x[i] > lower[i] {
          step = (x[i] - lower[i]) * 0.75
        }
        if step.abs() < 2.2250738585072014e-308 {
          step = x[i]
        }
        if step == 0.0 {
          1.0
        } else {
          step
        }
      }
    }
  ]
}

///|
fn nlopt_mlsl_radius(
  widths : ArrayView[Double],
  axes : ArrayView[Int32],
  count : Int32,
) -> Double raise OptimizeError {
  let n = axes.length().to_double()
  // The pinned implementation uses integer division for n/2.
  let z = (axes.length() / 2).to_double()
  let gamma = (@math.pow(2.0 * @math.PI * z, 1.0 / n) * z).sqrt() *
    @math.exp(-0.5)
  let mut prefactor = (1.0 / @math.PI).sqrt() * @math.pow(gamma * 2.0, 1.0 / n)
  for axis in axes {
    prefactor *= @math.pow(widths[axis], 1.0 / n)
  }
  let radius = prefactor *
    @math.pow(@math.ln(count.to_double()) / count.to_double(), 1.0 / n)
  if !radius.is_finite() || !(radius * radius).is_finite() {
    raise OptimizeError::NumericalFailure("MLSL radius overflow")
  }
  radius
}

///|
/// NLopt 2.11.0-derived random `NLOPT_GN_MLSL`, `NLOPT_G_MLSL` and
/// `NLOPT_GD_MLSL` with a derivative-free subsidiary.
/// The subsidiary solver is NLopt-derived Nelder-Mead, Subplex or COBYLA and
/// must have a nonzero `local_step_tolerance`. Its initial step follows NLopt's default
/// box heuristic. The low 32 bits of `seed`
/// initialize a private MT19937 stream. `max_iterations` limits sampling
/// rounds and is an nlopt4m extension. A target is reached only when the
/// objective is strictly less than `target_value`. Other subsidiary solvers,
/// time limits and cancellation are not yet supported.
/// The `GD` name in NLopt normally selects a gradient-based default local
/// solver; this API defaults to Nelder-Mead and provides no gradient local
/// solvers. A COBYLA roundoff or iteration-limit failure raises a numerical error.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_mlsl(
///     x => x[0] * x[0],
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     local_solver=Cobyla,
///     local_step_tolerance={ absolute: 0.0, relative: 0.05, },
///     max_evaluations=100,
///   )
///   assert_true(result.value <= 0.64)
/// }
/// ```
#alias(nlopt_g_mlsl)
#alias(nlopt_gd_mlsl)
pub fn nlopt_gn_mlsl(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64,
  local_step_tolerance~ : @common.Tolerance,
  local_solver~ : NloptMlslLocal = NelderMead,
  population_size~ : Int32 = 0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  local_value_tolerance? : @common.Tolerance,
) -> NloptMlslSolution raise {
  let (result, _) = nlopt_mlsl(
    objective,
    initial,
    lower,
    upper,
    seed~,
    local_step_tolerance~,
    local_solver~,
    population_size~,
    max_iterations~,
    max_evaluations~,
    target_value?,
    local_value_tolerance?,
    sobol=false,
    gradient_objective=None,
  )
  result
}

///|
/// NLopt-derived Sobol `NLOPT_GN_MLSL_LDS`, `NLOPT_G_MLSL_LDS` and
/// `NLOPT_GD_MLSL_LDS` with a derivative-free subsidiary.
/// Uses up to 1111 dimensions and skips NLopt's initial power-of-two prefix.
/// `seed` is used only if the 32-bit Sobol sequence is exhausted.
/// The subsidiary solvers and stopping limits match `nlopt_gn_mlsl`.
///
/// ```mbt check
/// test {
///   let points : Array[Array[Double]] = []
///   let result = @search.nlopt_gn_mlsl_lds(
///     x => {
///       points.push(x.to_owned())
///       x[0] * x[0] + x[1] * x[1]
///     },
///     [0.8, 1.8],
///     [-1.0, 0.0],
///     [1.0, 2.0],
///     local_step_tolerance={ absolute: 0.0, relative: 0.05, },
///     max_evaluations=5,
///   )
///   assert_eq(points[1], [0.1875, 1.9375])
///   assert_true(result.termination is EvaluationLimit)
/// }
/// ```
#alias(nlopt_g_mlsl_lds)
#alias(nlopt_gd_mlsl_lds)
pub fn nlopt_gn_mlsl_lds(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  local_step_tolerance~ : @common.Tolerance,
  seed~ : UInt64 = 0UL,
  local_solver~ : NloptMlslLocal = NelderMead,
  population_size~ : Int32 = 0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  local_value_tolerance? : @common.Tolerance,
) -> NloptMlslSolution raise {
  let (result, _) = nlopt_mlsl(
    objective,
    initial,
    lower,
    upper,
    seed~,
    local_step_tolerance~,
    local_solver~,
    population_size~,
    max_iterations~,
    max_evaluations~,
    target_value?,
    local_value_tolerance?,
    sobol=true,
    gradient_objective=None,
  )
  result
}

///|
fn nlopt_mlsl(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64,
  local_step_tolerance~ : @common.Tolerance,
  local_solver~ : NloptMlslLocal,
  population_size~ : Int32,
  max_iterations~ : Int32,
  max_evaluations~ : Int32,
  target_value? : Double,
  local_value_tolerance? : @common.Tolerance,
  sobol~ : Bool,
  gradient_objective~ : ((ArrayView[Double]) -> (Double, Array[Double]) raise)?,
) -> (NloptMlslSolution, @constrained.NloptSlsqpTermination?) raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  @support.validate_tolerance(Some(local_step_tolerance))
  @support.validate_tolerance(local_value_tolerance)
  if population_size < 0 {
    raise OptimizeError::InvalidInput("invalid MLSL population size")
  }
  let samples_per_round = if population_size == 0 { 4 } else { population_size }
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let sequence = if sobol {
    guard @rng.nlopt_sobol(initial.length()) is Some(sequence) else {
      raise OptimizeError::InvalidInput(
        "NLopt Sobol supports at most 1111 dimensions",
      )
    }
    let anticipated = initial.length().reinterpret_as_uint() * 10U +
      samples_per_round.reinterpret_as_uint()
    sequence.skip_initial(anticipated)
    Some(sequence)
  } else {
    None
  }
  let initial_value = value_only(objective, initial)
  let axes = [ for i in 0..<widths.length() => i ]
  let random = @rng.nlopt_mt19937(seed)
  let samples : Array[NloptMlslPoint] = [
    {
      x: initial.to_owned(),
      value: initial_value,
      minimized: false,
      closest_point: None,
      closest_minimum: None,
    },
  ]
  let minima : Array[NloptMlslPoint] = []
  let mut best = initial.to_owned()
  let mut best_value = initial_value
  let mut best_is_sample = true
  let mut evaluations = 1
  let mut iterations = 0
  let mut local_searches = 0
  let mut termination : NloptMlslTermination = IterationLimit
  let mut local_failure : @constrained.NloptSlsqpTermination? = None
  let mut stopped = false
  if evaluations >= max_evaluations {
    termination = EvaluationLimit
    stopped = true
  } else if target_value is Some(target) && initial_value < target {
    termination = StopValue
    stopped = true
  }
  while !stopped && iterations < max_iterations {
    let round_best = best
    let round_best_value = best_value
    for _ in 0..<samples_per_round {
      let point = initial.to_owned()
      match sequence {
        Some(sequence) => {
          let unit = sequence.next(random)
          for axis in axes {
            point[axis] = lo[axis] + widths[axis] * unit[axis]
          }
        }
        None =>
          // NLopt still draws for fixed coordinates.
          for axis in axes {
            point[axis] = random.uniform(lower=lo[axis], upper=hi[axis])
          }
      }
      let value = value_only(objective, point[:])
      evaluations += 1
      let sample : NloptMlslPoint = {
        x: point,
        value,
        minimized: false,
        closest_point: None,
        closest_minimum: None,
      }
      samples.push(sample)
      if value <= best_value {
        best = point.copy()
        best_value = value
        best_is_sample = true
      }
      if evaluations >= max_evaluations {
        termination = EvaluationLimit
        stopped = true
        break
      }
      if target_value is Some(target) && value < target {
        termination = StopValue
        stopped = true
        break
      }
      for other in samples {
        if other.value < value {
          let distance = nlopt_mlsl_distance(point[:], other.x[:], axes[:])
          if sample.closest_point is None ||
            (sample.closest_point is Some(old) && distance < old) {
            sample.closest_point = Some(distance)
          }
        } else if other.value > value && !other.minimized {
          let distance = nlopt_mlsl_distance(point[:], other.x[:], axes[:])
          if other.closest_point is None ||
            (other.closest_point is Some(old) && distance < old) {
            other.closest_point = Some(distance)
          }
        }
      }
      for other in minima {
        if other.value < value {
          let distance = nlopt_mlsl_distance(point[:], other.x[:], axes[:])
          if sample.closest_minimum is None ||
            (sample.closest_minimum is Some(old) && distance < old) {
            sample.closest_minimum = Some(distance)
          }
        }
      }
    }
    iterations += 1
    if stopped {
      break
    }
    let radius = nlopt_mlsl_radius(widths[:], axes[:], samples.length())
    let order = [ for i in 0..<samples.length() => i ]
    order.sort_by((a, b) => {
      let comparison = samples[a].value.compare(samples[b].value)
      if comparison == 0 {
        b.compare(a)
      } else {
        comparison
      }
    })
    let local_count = @math.ceil(0.3 * samples.length().to_double()).to_int()
    for j in 0..<local_count {
      let point = samples[order[j]]
      if point.minimized {
        continue
      }
      let mut eligible = !(point.closest_point is Some(distance) &&
        distance <= radius * radius) &&
        !(point.closest_minimum is Some(distance) && distance <= radius * radius)
      if eligible {
        let boundary = 1.0e-6 * radius
        for axis in axes {
          if (
              point.x[axis] - lo[axis] <= boundary ||
              hi[axis] - point.x[axis] <= boundary
            ) &&
            widths[axis] > boundary {
            eligible = false
            break
          }
        }
      }
      if !eligible {
        continue
      }
      let steps = nlopt_mlsl_steps(point.x[:], lo[:], hi[:])
      let local_objective : (ArrayView[Double]) -> Double raise = x => {
        evaluations += 1
        value_only(objective, x)
      }
      let (local_x, local_value, failure) = match gradient_objective {
        Some(gradient_objective) => {
          let result = @constrained.nlopt_ld_slsqp(
            x => {
              evaluations += 1
              let (value, gradient, _) = @support.evaluate(
                gradient_objective, x,
              )
              {
                value,
                gradient,
                constraints: {
                  equalities: [],
                  inequalities: [],
                  equality_jacobian: [],
                  inequality_jacobian: [],
                },
              }
            },
            point.x[:],
            lo[:],
            hi[:],
            equality_count=0,
            inequality_count=0,
            max_evaluations=max_evaluations - evaluations,
            target_value?,
            step_tolerance=local_step_tolerance,
            value_tolerance?=local_value_tolerance,
          )
          let failure = match result.termination {
            RoundoffLimited
            | Incompatible
            | SubproblemIterationLimit
            | IterationLimit => Some(result.termination)
            _ => None
          }
          (result.x, result.value, failure)
        }
        None =>
          match local_solver {
            NelderMead => {
              let result = nlopt_nelder_mead(
                local_objective,
                point.x[:],
                lo[:],
                hi[:],
                steps[:],
                max_iterations=2147483647,
                max_evaluations=max_evaluations - evaluations,
                target_value?,
                step_tolerance=local_step_tolerance,
                value_tolerance?=local_value_tolerance,
              )
              (result.x, result.value, None)
            }
            Subplex => {
              let result = nlopt_subplex(
                local_objective,
                point.x[:],
                lo[:],
                hi[:],
                steps[:],
                max_iterations=2147483647,
                max_evaluations=max_evaluations - evaluations,
                target_value?,
                step_tolerance=local_step_tolerance,
                value_tolerance?=local_value_tolerance,
              )
              (result.x, result.value, None)
            }
            Cobyla => {
              let result = nlopt_ln_cobyla(
                x => {
                  value: local_objective(x),
                  equalities: [],
                  inequalities: [],
                },
                point.x[:],
                lo[:],
                hi[:],
                steps[:],
                equality_count=0,
                inequality_count=0,
                max_iterations=2147483647,
                max_evaluations=max_evaluations - evaluations,
                target_value?,
                step_tolerance=local_step_tolerance,
                value_tolerance?=local_value_tolerance,
              )
              match result.termination {
                Roundoff | IterationLimit =>
                  raise OptimizeError::NumericalFailure(
                    "MLSL COBYLA local search failed",
                  )
                _ => ()
              }
              (result.x, result.value, None)
            }
          }
      }
      local_searches += 1
      if failure is Some(reason) {
        local_failure = Some(reason)
        best = round_best
        best_value = round_best_value
        stopped = true
        break
      }
      point.minimized = true
      minima.push({
        x: local_x,
        value: local_value,
        minimized: true,
        closest_point: None,
        closest_minimum: None,
      })
      if local_value < best_value ||
        (local_value == best_value && !best_is_sample) {
        best = local_x.copy()
        best_value = local_value
        best_is_sample = false
      }
      if target_value is Some(target) && local_value < target {
        termination = StopValue
        stopped = true
        break
      }
      if evaluations >= max_evaluations {
        termination = EvaluationLimit
        stopped = true
        break
      }
      for other in samples {
        if !other.minimized && other.value > local_value {
          let distance = nlopt_mlsl_distance(local_x[:], other.x[:], axes[:])
          if other.closest_minimum is None ||
            (other.closest_minimum is Some(old) && distance < old) {
            other.closest_minimum = Some(distance)
          }
        }
      }
    }
  }
  (
    {
      x: best,
      value: best_value,
      iterations,
      evaluations,
      local_searches,
      termination,
    },
    local_failure,
  )
}
