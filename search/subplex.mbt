///|
priv suberror SubplexStop {
  SubplexStop
}

///|
fn subplex_group_size(
  order : ArrayView[Int32],
  progress : ArrayView[Double],
  start : Int32,
) -> Int32 {
  let remaining = order.length() - start
  if remaining <= 5 {
    return remaining
  }
  let mut total = 0.0
  for i in start..<order.length() {
    total += progress[order[i]]
  }
  let limit = remaining.min(7) - 2
  let mut prefix = progress[order[start]]
  let mut best_size = 2
  let mut best_score = -1.0
  for size in 2..<=limit {
    prefix += progress[order[start + size - 1]]
    let score = prefix / size.to_double() -
      (total - prefix) / (remaining - size).to_double()
    if score > best_score {
      best_score = score
      best_size = size
    }
  }
  best_size
}

///|
/// Subplex-style bounded search using Nelder-Mead in adaptively ordered
/// subspaces of two to five free coordinates (one in one dimension).
/// Coordinates are ranked by normalized progress in the preceding sweep.
/// A shared normalized step decreases when a sweep makes little progress.
/// This independent implementation is not NLopt's exact Sbplx implementation.
///
/// The returned best includes interrupted local searches; all objective
/// evaluations share the global budget and observer. Stagnation and a
/// reached target do not certify local or global optimality.
///
/// ```mbt check
/// test {
///   let result = @search.subplex(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.8],
///     [0.0],
///     [1.0],
///     target_value=1.0e-6,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn subplex(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step~ : Double = 0.1,
  step_tolerance~ : Double = 1.0e-8,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> SearchSolution raise {
  validate_search_options(
    initial_step, step_tolerance, max_iterations, max_evaluations, target_value,
  )
  let (lo, hi, widths) = validate_box(initial, lower, upper)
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
  if run.stop() is Some(reason) {
    return run.result(0, reason)
  }
  let order = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if order.is_empty() {
    return run.result(0, Stagnated)
  }
  let progress = widths.map(width => {
    if width > 0.0 {
      initial_step
    } else {
      0.0
    }
  })
  let current = start
  let mut step = initial_step
  for iteration in 0..<max_iterations {
    if step <= step_tolerance {
      return run.result(iteration, Stagnated)
    }
    let previous = current.copy()
    order.sort_by((a, b) => {
      let comparison = progress[b].compare(progress[a])
      if comparison == 0 {
        a.compare(b)
      } else {
        comparison
      }
    })
    let mut group_start = 0
    while group_start < order.length() {
      let size = subplex_group_size(order[:], progress[:], group_start)
      let axes = order[group_start:group_start + size]
      let sub_initial = axes.map(axis => current[axis])
      let sub_lower = axes.map(axis => lo[axis])
      let sub_upper = axes.map(axis => hi[axis])
      let local_result = nelder_mead(
        x => {
          let full = current.copy()
          for k in 0..<axes.length() {
            full[axes[k]] = x[k]
          }
          let trial_value = run.evaluate(full)
          if run.stop() is Some(_) {
            raise SubplexStop
          }
          trial_value
        },
        sub_initial[:],
        sub_lower[:],
        sub_upper[:],
        initial_step=step,
        step_tolerance=(step * 0.25).max(step_tolerance),
        max_evaluations=max_evaluations - run.evaluations,
        target_value?,
      ) catch {
        SubplexStop =>
          match run.stop() {
            Some(reason) => return run.result(iteration, reason)
            None =>
              raise OptimizeError::NumericalFailure(
                "subplex stop without reason",
              )
          }
        error => raise error
      }
      for k in 0..<axes.length() {
        current[axes[k]] = local_result.x[k]
      }
      group_start += size
    }
    let mut largest_change = 0.0
    for axis in order {
      let change = (current[axis] - previous[axis]).abs() / widths[axis]
      progress[axis] = change
      largest_change = largest_change.max(change)
    }
    if largest_change < 0.1 * step {
      step *= 0.1
    } else {
      step = largest_change.min(1.0).max(0.1 * step)
    }
  }
  run.result(max_iterations, MaxIterations)
}
