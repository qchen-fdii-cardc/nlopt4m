///|
#derive(Debug)
pub(all) suberror BenchmarkError {
  InvalidInput(String)
  NumericalFailure(String)
}

///|
#derive(Debug, Eq, ToJson)
pub(all) enum BenchmarkAlgorithm {
  Bfgs
  Lbfgs
  DifferentialEvolution
  ParticleSwarm
  PatternSearch
  NelderMead
  ExternalPattern
  Direct
}

///|
#derive(Debug, ToJson)
pub(all) struct HistoryEntry {
  evaluation : Int32
  seconds : Double
  best_value : Double
}

///|
/// A run records first target hit and improving feasible evaluations. It is
/// intentionally a partial benchmark schema, not upstream JSONL parity.
#derive(Debug, ToJson)
pub(all) struct RunRecord {
  problem : Problem
  algorithm : BenchmarkAlgorithm
  seed : UInt64
  dimension : Int32
  budget : Int32
  evaluations : Int32
  gradient_calls : Int32
  derivative_mode : String
  initialization : String
  transformation : Transformation?
  noise : NoiseOptions?
  noise_stream_seed : UInt64?
  noise_draws : Int32
  observed_best : ObservedPoint?
  recommendation : ScoredPoint?
  validation_evaluations : Int32
  reference_value : Double
  target_value : Double
  best_value : Double?
  best_x : Array[Double]?
  hit_evaluation : Int32?
  hit_seconds : Double?
  seconds : Double
  history : Array[HistoryEntry]
  termination : String
  error : String?
}

///|
priv struct Measurements {
  mut evaluations : Int32
  mut gradient_calls : Int32
  mut best : Double?
  mut best_x : Array[Double]?
  mut hit : Int32?
  mut hit_seconds : Double?
  mut observed_best : ObservedPoint?
  history : Array[HistoryEntry]
}

///|
priv suberror BenchmarkBudget {
  Exhausted
}

///|
fn sample_start(state : Ref[UInt64]) -> Double {
  state.val += 0x9e3779b97f4a7c15UL
  let mut z = state.val
  z = z.lxor(z >> 30) * 0xbf58476d1ce4e5b9UL
  z = z.lxor(z >> 27) * 0x94d049bb133111ebUL
  z = z.lxor(z >> 31)
  (z >> 11).to_double() / 9007199254740992.0
}

///|
fn start_point(
  n : Int32,
  lo : Double,
  hi : Double,
  seed : UInt64,
  reference_start : Bool,
) -> Array[Double] {
  if reference_start {
    let random = instance_rng(seed)
    [
      for _ in 0..<n => lo + (hi - lo) * random.double()
    ]
  } else {
    let random = Ref(seed)
    [
      for _ in 0..<n => lo + (hi - lo) * sample_start(random)
    ]
  }
}

///|
/// Return the seeded local-search start used by `run`. Fixed-dimension
/// problems use their own dimension, regardless of the requested dimension.
/// Population, DIRECT, and external-pattern algorithms use their own initialization.
///
/// ```mbt check
/// test {
///   let start = @benchmarks.benchmark_start(Sphere, 42UL, dimension=2)
///   assert_eq(start.length(), 2)
///   assert_true(start.all(x => x >= -5.0 && x <= 5.0))
/// }
/// ```
pub fn benchmark_start(
  problem : Problem,
  seed : UInt64,
  dimension~ : Int32 = 4,
  reference_start~ : Bool = false,
) -> Array[Double] raise BenchmarkError {
  let (n, lo, hi) = problem_parameters(problem, dimension)
  start_point(n, lo, hi, seed, reference_start)
}

///|
/// Run one seeded benchmark from the catalog, with monotonic elapsed times.
/// The initial point uses SplitMix64 as in nlopt4r's benchmark runner.
/// `reference_start=true` uses the ChaCha8 initial point from its native
/// NLopt comparison harness instead. Global solvers use Rust-compatible
/// seed expansion and sampling for their own populations.
/// Evaluations outside the benchmark box are not counted as feasible hits.
/// A supplied transformation is validated and copied into the run record;
/// nonlinear feasibility is evaluated in base coordinates.
/// With noise enabled, target histories use latent values, while solvers see
/// noisy values and never stop on the hidden target. Analytic gradients remain
/// noise-free; finite-difference probes each consume a fresh noisy evaluation.
pub fn run(
  problem : Problem,
  algorithm : BenchmarkAlgorithm,
  seed : UInt64,
  dimension~ : Int32 = 4,
  budget_per_dimension~ : Int32 = 1000,
  transformation? : Transformation,
  noise? : NoiseOptions,
  reference_start~ : Bool = false,
) -> RunRecord raise BenchmarkError {
  let (n, lo, hi) = problem_parameters(problem, dimension)
  if budget_per_dimension <= 0 || budget_per_dimension > 2147483647 / n {
    raise BenchmarkError::InvalidInput(
      "benchmark budget must be positive and representable",
    )
  }
  let instance = match transformation {
    None => None
    Some(value) => {
      validate_transformation(value, problem, n, lo, hi)
      Some({
        ..value,
        shift: value.shift.copy(),
        rotation: value.rotation.map(row => row.copy()),
      })
    }
  }
  if noise is Some(options) &&
    (
      !options.standard_deviation.is_finite() ||
      options.standard_deviation <= 0.0
    ) {
    raise BenchmarkError::InvalidInput(
      "noise standard deviation must be positive and finite",
    )
  }
  let noise_seed = noise.map(options => {
    instance_rng(
      options.seed ^ instance_identity(problem, n) ^ 0xe7037ed1a0b428dbUL,
    ).uint64() ^
    seed
  })
  let sampler : NoiseSampler? = match (noise, noise_seed) {
    (Some(options), Some(stream_seed)) =>
      Some({ options, random: instance_rng(stream_seed), draws: 0, })
    _ => None
  }
  let budget = budget_per_dimension * n
  let reference = reference_value(problem, n)
  let target = reference + 1.0e-6 * (1.0 + reference.abs())
  let solver_target = if problem is SimplexQp ||
    problem is DiskLinear ||
    noise is Some(_) {
    None
  } else {
    Some(target)
  }
  let lower = Array::make(n, lo)
  let upper = Array::make(n, hi)
  let start = start_point(n, lo, hi, seed, reference_start)
  let started = @bench.monotonic_clock_start()
  let measured : Measurements = {
    evaluations: 0,
    gradient_calls: 0,
    best: None,
    best_x: None,
    hit: None,
    hit_seconds: None,
    observed_best: None,
    history: [],
  }
  let finite_difference = problem is Ackley ||
    problem is Alpine ||
    problem is Schwefel222
  let measure : (ArrayView[Double]) -> Double raise = x => {
    if measured.evaluations >= budget {
      raise BenchmarkBudget::Exhausted
    }
    let base = match instance {
      None => x.to_owned()
      Some(value) => instance_point(problem, value, x)
    }
    let value = objective_value(problem, base[:])
    measured.evaluations += 1
    if !value.is_finite() {
      raise @nlopt4m.OptimizeError::InvalidEvaluation(
        "benchmark objective must be finite",
      )
    }
    let observed = match sampler {
      None => value
      Some(s) => value + s.sample()
    }
    if !observed.is_finite() {
      raise @nlopt4m.OptimizeError::NumericalFailure("noisy objective overflow")
    }
    let seconds = @bench.monotonic_clock_end(started) / 1.0e6
    if !seconds.is_finite() || seconds < 0.0 {
      raise @nlopt4m.OptimizeError::NumericalFailure(
        "invalid benchmark elapsed time",
      )
    }
    let is_feasible = x.all(coordinate => coordinate >= lo && coordinate <= hi) &&
      feasible(problem, base[:])
    if is_feasible {
      if sampler is Some(_) &&
        (
          measured.observed_best is None ||
          (
            measured.observed_best is Some(best) &&
            observed < best.point.observed_value
          )
        ) {
        measured.observed_best = Some({
          evaluation: measured.evaluations,
          point: {
            x: x.to_owned(),
            observed_value: observed,
            true_value: value,
            feasible: true,
          },
        })
      }
      if measured.best is None || (measured.best is Some(best) && value < best) {
        measured.best = Some(value)
        measured.best_x = Some(x.to_owned())
        measured.history.push({
          evaluation: measured.evaluations,
          seconds,
          best_value: value,
        })
      }
      if value <= target && measured.hit is None {
        measured.hit = Some(measured.evaluations)
        measured.hit_seconds = Some(seconds)
      }
    }
    observed
  }
  let evaluate : (ArrayView[Double]) -> (Double, Array[Double]) raise = x => {
    measured.gradient_calls += 1
    let value = measure(x)
    if !finite_difference {
      let base = match instance {
        None => x.to_owned()
        Some(t) => instance_point(problem, t, x)
      }
      let base_gradient = objective(problem, base[:]).1
      let analytic_gradient = match instance {
        None => base_gradient
        Some(t) => instance_gradient(t, base_gradient[:])
      }
      (value, analytic_gradient)
    } else {
      let probe = x.to_owned()
      let gradient = Array::make(n, 0.0)
      for i in 0..<n {
        let h = 6.055454452393343e-6 * (1.0 + x[i].abs())
        probe[i] = x[i] + h
        let plus = measure(probe[:])
        probe[i] = x[i] - h
        let minus = measure(probe[:])
        probe[i] = x[i]
        gradient[i] = (plus - minus) / (2.0 * h)
      }
      (value, gradient)
    }
  }
  let outcome : (String, String?, (Array[Double], Double)?) = try {
    match algorithm {
      Bfgs | Lbfgs => {
        let selected = if algorithm is Bfgs {
          @nlopt4m.Algorithm::Bfgs
        } else {
          @nlopt4m.Algorithm::Lbfgs(10)
        }
        let result = @nlopt4m.minimize(
          evaluate,
          start[:],
          algorithm=selected,
          line_search=if algorithm is Lbfgs { StrongWolfe } else { Armijo },
          max_evaluations=budget,
          max_iterations=budget,
          recover_errors=true,
        )
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
      DifferentialEvolution => {
        let result = @nlopt4m.differential_evolution(
          measure,
          lower[:],
          upper[:],
          seed~,
          max_evaluations=budget,
          max_generations=budget,
          target_value?=solver_target,
          rust_compatible_rng=true,
        )
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
      ParticleSwarm => {
        let result = @nlopt4m.particle_swarm(
          measure,
          lower[:],
          upper[:],
          seed~,
          max_evaluations=budget,
          max_generations=budget,
          target_value?=solver_target,
          rust_compatible_rng=true,
        )
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
      PatternSearch => {
        let result = @nlopt4m.pattern_search(
          measure,
          start[:],
          lower[:],
          upper[:],
          max_evaluations=budget,
          max_iterations=budget,
          target_value?=solver_target,
        )
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
      NelderMead => {
        let result = @nlopt4m.nelder_mead(
          measure,
          start[:],
          lower[:],
          upper[:],
          max_evaluations=budget,
          max_iterations=budget,
          target_value?=solver_target,
        )
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
      Direct => {
        let result = @nlopt4m.direct(
          measure,
          lower[:],
          upper[:],
          max_evaluations=budget,
          max_iterations=budget,
          target_value?=solver_target,
        )
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
      ExternalPattern => {
        let result = external_pattern(measure, n, lo, hi, budget, solver_target)
        ("\{Repr(result.termination)}", None, Some((result.x, result.value)))
      }
    }
  } catch {
    BenchmarkBudget::Exhausted => ("MaxEvaluations", None, None)
    @nlopt4m.LocalSearchFailure::Failed(source~, checkpoint~, ..) =>
      if source is BenchmarkBudget::Exhausted {
        ("MaxEvaluations", None, Some((checkpoint.x, checkpoint.value)))
      } else {
        (
          "Error",
          Some("\{Repr(source)}"),
          Some((checkpoint.x, checkpoint.value)),
        )
      }
    @nlopt4m.EvaluationContextError::SearchFailure(last_point~, ..) as error =>
      ("Error", Some("\{Repr(error)}"), Some((last_point.x, last_point.value)))
    error => ("Error", Some("\{error}"), None)
  }
  let seconds = @bench.monotonic_clock_end(started) / 1.0e6
  if !seconds.is_finite() || seconds < 0.0 {
    raise BenchmarkError::NumericalFailure("invalid benchmark elapsed time")
  }
  let recommendation : ScoredPoint? = match (noise, outcome.2) {
    (Some(_), Some((x, observed_value))) => {
      let base = match instance {
        None => x.copy()
        Some(t) => instance_point(problem, t, x[:])
      }
      let true_value = objective_value(problem, base[:])
      if !true_value.is_finite() {
        raise BenchmarkError::NumericalFailure(
          "recommendation score is non-finite",
        )
      }
      Some({
        x,
        observed_value,
        true_value,
        feasible: x.all(coordinate => coordinate >= lo && coordinate <= hi) &&
        feasible(problem, base[:]),
      })
    }
    _ => None
  }
  {
    problem,
    algorithm,
    seed,
    dimension: n,
    budget,
    evaluations: measured.evaluations,
    gradient_calls: measured.gradient_calls,
    derivative_mode: if measured.gradient_calls == 0 {
      "value-only"
    } else if finite_difference {
      if noise is Some(_) {
        "counted-central-difference/noisy-values"
      } else {
        "counted-central-difference"
      }
    } else if noise is Some(_) {
      "noise-free-analytic-gradient/noisy-values"
    } else {
      "analytic-forward-chain-rule"
    },
    initialization: if algorithm is DifferentialEvolution ||
      algorithm is ParticleSwarm {
      "population"
    } else if algorithm is Direct {
      "box-center"
    } else if algorithm is ExternalPattern {
      "midpoint"
    } else if reference_start {
      "reference-chacha8"
    } else {
      "benchmark-splitmix64"
    },
    transformation: instance,
    noise,
    noise_stream_seed: noise_seed,
    noise_draws: match sampler {
      Some(s) => s.draws
      None => 0
    },
    observed_best: measured.observed_best,
    recommendation,
    validation_evaluations: if recommendation is Some(_) {
      1
    } else {
      0
    },
    reference_value: reference,
    target_value: target,
    best_value: measured.best,
    best_x: measured.best_x,
    hit_evaluation: measured.hit,
    hit_seconds: measured.hit_seconds,
    seconds,
    history: measured.history,
    termination: outcome.0,
    error: outcome.1,
  }
}
