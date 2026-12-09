///|
/// Separate NLopt-derived original DIRECT, restricted to finite value-only
/// objectives on finite boxes. Existing `direct` and constrained variants are
/// unchanged. Selected pinned NLopt-C trajectories and budget stops match;
/// nonlinear/hidden constraints, stop tolerances, time limits and cancellation
/// are not supported. The evaluation limit is checked after a complete round
/// and may be exceeded, even when it is below the initialization cost.
/// `max_iterations` limits rounds after initialization, not NLopt iterations.
/// Fixed dimensions are removed; an all-fixed box is evaluated once and
/// reports one evaluation (the NLopt wrapper reports zero).
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_orig_direct(
///     x => x[0] * x[0],
///     [-1.0],
///     [1.0],
///     max_evaluations=20,
///   )
///   assert_true(result.value < 0.01)
/// }
/// ```
pub fn nlopt_gn_orig_direct(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
) -> NloptDirectSolution raise {
  nlopt_orig_direct_impl(
    objective, lower, upper, false, max_iterations, max_evaluations,
  )
}

///|
/// Locally biased original DIRECT with the restrictions of
/// `nlopt_gn_orig_direct`; independent from `direct_l`.
pub fn nlopt_gn_orig_direct_l(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
) -> NloptDirectSolution raise {
  nlopt_orig_direct_impl(
    objective, lower, upper, true, max_iterations, max_evaluations,
  )
}

///|
fn nlopt_orig_direct_impl(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  locally_biased : Bool,
  max_iterations : Int32,
  max_evaluations : Int32,
) -> NloptDirectSolution raise {
  validate_search_limits(max_iterations, max_evaluations, None)
  let (lo, hi, widths) = validate_box(lower, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.is_empty() {
    return {
      x: lo.copy(),
      value: value_only(objective, lo),
      iterations: 0,
      evaluations: 1,
      termination: FixedDomain,
    }
  }
  let free_lower = axes.map(axis => lo[axis])
  let free_upper = axes.map(axis => hi[axis])
  let result = @nlopt_orig_direct.minimize(
    free => {
      let full = lo.copy()
      for i, axis in axes {
        full[axis] = free[i]
      }
      objective(full)
    },
    free_lower,
    free_upper,
    locally_biased~,
    max_evaluations~,
    max_iterations~,
  )
  let x = lo.copy()
  for i, axis in axes {
    x[axis] = result.x[i]
  }
  {
    x,
    value: result.value,
    iterations: result.iterations,
    evaluations: result.evaluations,
    termination: match result.stop {
      EvaluationLimit => EvaluationLimit
      IterationLimit => IterationLimit
    },
  }
}
