// Adapted from NLopt 2.11.0 src/algs/neldermead/sbplx.c.
// Copyright (c) 2007-2014 Massachusetts Institute of Technology
// The MIT license notice is reproduced in nlopt_nelder_mead.mbt.

///|
fn nlopt_subplex_group_size(
  order : ArrayView[Int32],
  progress : ArrayView[Double],
  start : Int32,
  total : Double,
  previous_norm : Double,
) -> Int32 {
  let n = order.length()
  if start + 2 >= n {
    return n - start
  }
  let mut norm = previous_norm + progress[order[start]].abs()
  let mut best_score : Double? = None
  let mut best_size = 2
  for k in (start + 1)..<n.min(start + 5) {
    norm += progress[order[k]].abs()
    if n - (k + 1) >= 2 {
      let score = norm / (k + 1).to_double() -
        (total - norm) / (n - k - 1).to_double()
      if best_score is None || (best_score is Some(best) && score > best) {
        best_score = Some(score)
        best_size = k + 1 - start
      }
    }
  }
  best_size
}

///|
/// NLopt-derived Subplex search with per-coordinate starting steps. It uses
/// NLopt's progress-based subspaces, simplex diameter reduction and step
/// updates. The target is strict, and each objective call counts against the
/// shared budget. Infinite bounds and fixed coordinates are allowed.
///
/// Function and weighted coordinate tolerance controls follow NLopt's outer
/// sweep tests. With fixed coordinates, weights follow NLopt 2.11.0's
/// dimension-elimination behavior. Time limits are not supported.
/// Equal-progress ties use coordinate order; NLopt's sort can resolve them
/// differently. `max_iterations` counts completed subspace sweeps.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_subplex(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.8],
///     [0.0],
///     [1.0],
///     [0.1],
///     target_value=1.0e-6,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
#alias(nlopt_ln_sbplx)
pub fn nlopt_subplex(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step : ArrayView[Double],
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
  step_weights? : Array[Double],
) -> NloptSimplexSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let order = nlopt_simplex_axes(initial, lower, upper, initial_step)
  nlopt_simplex_validate_tolerances(
    initial.length(),
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    step_weights,
  )
  let steps = initial_step.to_owned()
  let progress = Array::make(initial.length(), 0.0)
  let run : NloptSimplexRun = {
    objective,
    lower: lower.to_owned(),
    upper: upper.to_owned(),
    axes: order.copy(),
    max_evaluations,
    target_value,
    step_tolerance: None,
    value_tolerance: None,
    absolute_step_tolerances: None,
    step_weights: nlopt_simplex_weights(step_weights, order[:]),
    best: initial.to_owned(),
    best_value: 0.0,
    evaluations: 0,
    iterations: 0,
    termination: FixedDomain,
    value_spread: 0.0,
  }
  let mut sweeps = 0
  if order.is_empty() {
    run.best_value = value_only(objective, run.best[:])
    run.evaluations = 1
  } else {
    let stopped = try {
      ignore(run.evaluate(run.best.copy()))
      false
    } catch {
      NloptSimplexStop => true
      error => raise error
    }
    if !stopped {
      for ;; {
        if sweeps >= max_iterations {
          run.termination = IterationLimit
          break
        }
        let previous = run.best.copy()
        order.sort_by((a, b) => {
          let comparison = progress[b].abs().compare(progress[a].abs())
          if comparison == 0 {
            a.compare(b)
          } else {
            comparison
          }
        })
        let mut total = 0.0
        for axis in order {
          total += progress[axis].abs()
        }
        if !total.is_finite() {
          raise OptimizeError::NumericalFailure("subplex progress overflow")
        }
        let mut start = 0
        let mut previous_norm = 0.0
        let mut groups = 0
        let mut interrupted = false
        let mut maximum_spread = 0.0
        while start < order.length() {
          let size = nlopt_subplex_group_size(
            order[:],
            progress[:],
            start,
            total,
            previous_norm,
          )
          run.axes.clear()
          for i in start..<(start + size) {
            run.axes.push(order[i])
            previous_norm += progress[order[i]].abs()
          }
          groups += 1
          run.iterations = 0
          run.termination = ParameterTolerance
          let stopped = try {
            run.run(steps[:], 2147483647, Some(run.best_value), 0.25)
            false
          } catch {
            NloptSimplexStop => true
            NloptSimplexInitialFailure => {
              run.termination = ParameterTolerance
              true
            }
            error => raise error
          }
          if stopped || run.termination != ParameterTolerance {
            interrupted = true
            break
          }
          maximum_spread = maximum_spread.max(run.value_spread)
          start += size
        }
        if interrupted {
          break
        }
        sweeps += 1
        if value_tolerance is Some(tolerance) {
          let old_value = run.best_value + maximum_spread
          let difference = (old_value - run.best_value).abs()
          if old_value.is_finite() &&
            (
              difference < tolerance.absolute ||
              difference <
              tolerance.relative *
              (run.best_value.abs() + old_value.abs()) *
              0.5 ||
              (tolerance.relative > 0.0 && run.best_value == old_value)
            ) {
            run.termination = FunctionTolerance
            break
          }
        }
        if step_tolerance is Some(_) || absolute_step_tolerances is Some(_) {
          let relative = match step_tolerance {
            Some(tolerance) => tolerance.relative
            None => 0.0
          }
          let common_absolute = match step_tolerance {
            Some(tolerance) => tolerance.absolute
            None => 0.0
          }
          let mut norm = 0.0
          let mut distance = 0.0
          let mut absolute_reached = common_absolute > 0.0 ||
            absolute_step_tolerances is Some(_)
          let mut steps_small = true
          for axis in order {
            let weight = match run.step_weights {
              Some(weights) => weights[axis]
              None => 1.0
            }
            let absolute = match absolute_step_tolerances {
              Some(tolerances) => tolerances[axis]
              None => common_absolute
            }
            norm += weight * run.best[axis].abs()
            distance += weight * (run.best[axis] - previous[axis]).abs()
            if (run.best[axis] - previous[axis]).abs() >= absolute {
              absolute_reached = false
            }
            if steps[axis].abs() * 0.25 > absolute &&
              steps[axis].abs() * 0.25 > relative * run.best[axis].abs() {
              steps_small = false
            }
          }
          if !norm.is_finite() || !distance.is_finite() {
            raise OptimizeError::NumericalFailure("subplex tolerance overflow")
          }
          if (distance < relative * norm || absolute_reached) && steps_small {
            run.termination = ParameterTolerance
            break
          }
        }
        let mut step_norm = 0.0
        let mut progress_norm = 0.0
        for axis in order {
          progress[axis] = run.best[axis] - previous[axis]
          step_norm += steps[axis].abs()
          progress_norm += progress[axis].abs()
        }
        if !step_norm.is_finite() || !progress_norm.is_finite() {
          raise OptimizeError::NumericalFailure("subplex step norm overflow")
        }
        let scale = if groups == 1 {
          0.25
        } else if step_norm > 0.0 {
          (progress_norm / step_norm).clamp(min=0.1, max=10.0)
        } else {
          run.termination = ParameterTolerance
          break
        }
        for axis in order {
          let magnitude = (steps[axis] * scale).abs()
          steps[axis] = if progress[axis] == 0.0 {
            -steps[axis] * scale
          } else if progress[axis] > 0.0 {
            magnitude
          } else {
            -magnitude
          }
          if !steps[axis].is_finite() {
            raise OptimizeError::NumericalFailure("subplex step overflow")
          }
        }
      }
    }
  }
  {
    x: run.best,
    value: run.best_value,
    iterations: sweeps,
    evaluations: run.evaluations,
    termination: run.termination,
  }
}
