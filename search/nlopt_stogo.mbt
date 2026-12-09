///|
/// Termination of the NLopt-derived StoGO search.
#derive(Debug, Eq)
pub(all) enum NloptStogoTermination {
  EvaluationLimit
  StopValue
  BoxLimit
  FixedDomain
}

///|
/// The best in-domain point evaluated by StoGO.
#derive(Debug)
pub(all) struct NloptStogoSolution {
  x : Array[Double]
  value : Double
  evaluations : Int32
  objective_calls : Int32
  boxes : Int32
  termination : NloptStogoTermination
}

///|
/// NLopt-derived deterministic StoGO on a finite box.
///
/// The initial point is validated but ignored unless all coordinates are fixed,
/// as in the pinned NLopt implementation. The combined callback always returns
/// a finite value and full gradient. Selected trajectories and budgets match
/// NLopt 2.11.0; this is not a claim of full equivalence. Function and step
/// tolerances, time limits and cancellation are unsupported. `max_boxes` adds
/// a safety limit not present in NLopt. `target_value` uses strict comparison.
/// NLopt reports success on its evaluation limit; this interface exposes the
/// limit as a distinct termination reason. Fixed coordinates are removed.
/// For an all-fixed box NLopt reports zero evaluations; `objective_calls`
/// records the single callback, which here still returns a gradient.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gd_stogo(
///     x => (x[0] * x[0], [2.0 * x[0]]),
///     [0.8],
///     [-1.0],
///     [1.0],
///     max_evaluations=20,
///   )
///   assert_true(result.value < 0.01)
/// }
/// ```
pub fn nlopt_gd_stogo(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  max_evaluations~ : Int32 = 10000,
  max_boxes~ : Int32 = 10000,
  target_value? : Double,
) -> NloptStogoSolution raise {
  nlopt_stogo_impl(
    objective, initial, lower, upper, false, 0, 0UL, max_evaluations, max_boxes,
    target_value,
  )
}

///|
/// Randomized NLopt-derived StoGO with a private seeded NLopt MT19937 stream.
/// `random_points=0` selects NLopt's default of twice the free dimension.
/// Other restrictions are those of `nlopt_gd_stogo`.
pub fn nlopt_gd_stogo_rand(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  random_points~ : Int32 = 0,
  max_evaluations~ : Int32 = 10000,
  max_boxes~ : Int32 = 10000,
  target_value? : Double,
) -> NloptStogoSolution raise {
  nlopt_stogo_impl(
    objective, initial, lower, upper, true, random_points, seed, max_evaluations,
    max_boxes, target_value,
  )
}

///|
fn nlopt_stogo_impl(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  randomized : Bool,
  random_points : Int32,
  seed : UInt64,
  max_evaluations : Int32,
  max_boxes : Int32,
  target_value : Double?,
) -> NloptStogoSolution raise {
  validate_search_limits(max_boxes, max_evaluations, target_value)
  if max_boxes == 0 || random_points < 0 {
    raise OptimizeError::InvalidInput("invalid StoGO search limits")
  }
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.is_empty() {
    let (value, _, _) = @support.evaluate(objective, initial)
    return {
      x: initial.to_owned(),
      value,
      evaluations: 0,
      objective_calls: 1,
      boxes: 0,
      termination: FixedDomain,
    }
  }
  if axes.length().to_int64() * 2L + 1L > 2147483647L {
    raise OptimizeError::InvalidInput("StoGO dimension too large")
  }
  let count = if !randomized {
    0
  } else if random_points == 0 {
    2 * axes.length()
  } else {
    random_points
  }
  let result = @nlopt_stogo.minimize(
    free => {
      let full = lo.copy()
      for i, axis in axes {
        full[axis] = free[i]
      }
      let (value, gradient, _) = @support.evaluate(objective, full)
      (value, axes.map(axis => gradient[axis]))
    },
    axes.map(axis => lo[axis]),
    axes.map(axis => hi[axis]),
    random_count=count,
    seed~,
    max_evaluations~,
    max_boxes~,
    target_value?,
  )
  let x = lo.copy()
  for i, axis in axes {
    x[axis] = result.best.x[i]
  }
  {
    x,
    value: result.best.value,
    evaluations: result.evaluations,
    objective_calls: result.evaluations,
    boxes: result.boxes,
    termination: match result.stop {
      EvaluationLimit => EvaluationLimit
      TargetReached => StopValue
      BoxLimit => BoxLimit
    },
  }
}
