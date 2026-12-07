///|
/// A bounded derivative-free trust-region search using a fully interpolated
/// quadratic model. It rebuilds the model at each iteration from two axial
/// points per free coordinate and mixed-coordinate points. The dense
/// spherical subproblem is solved before clipping its step to the box.
///
/// Unlike NLopt BOBYQA, this method does not maintain a smaller interpolation
/// set, update a minimum-change Hessian, or solve the box-constrained
/// quadratic subproblem directly. It can therefore require many more
/// evaluations and is not an implementation-equivalence claim.
///
/// All evaluations, including partial model construction, count toward the
/// budget; the best evaluated point is returned. `Stagnated` is not a
/// convergence certificate. Objective and observer errors propagate.
///
/// ```mbt check
/// test {
///   let result = @search.quadratic_search(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.8],
///     [0.0],
///     [1.0],
///     target_value=1.0e-8,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn quadratic_search(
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
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.length() > 46339 {
    raise OptimizeError::InvalidInput(
      "quadratic interpolation dimension overflow",
    )
  }
  quadratic_search_impl(
    objective,
    initial,
    BoxDomain(lo, hi, widths, axes),
    initial_step,
    step_tolerance,
    max_iterations,
    max_evaluations,
    target_value,
    observer,
  )
}

///|
priv enum QuadraticDomain {
  BoxDomain(Array[Double], Array[Double], Array[Double], Array[Int32])
  UnboundedDomain
}

///|
fn quadratic_search_impl(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  domain : QuadraticDomain,
  initial_step : Double,
  step_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
  observer : ((SearchEvent) -> SearchControl raise)?,
) -> SearchSolution raise {
  let (lo, hi, widths, axes) = match domain {
    BoxDomain(lo, hi, widths, axes) => (lo, hi, widths, axes)
    UnboundedDomain =>
      (
        [],
        [],
        Array::make(initial.length(), 1.0),
        [
          for i in 0..<initial.length() => i
        ],
      )
  }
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
  if axes.is_empty() {
    return run.result(0, Stagnated)
  }
  let mut current = start
  let mut current_value = value
  let mut radius = initial_step
  for iteration in 0..<max_iterations {
    if radius <= step_tolerance {
      return run.result(iteration, Stagnated)
    }
    let n = axes.length()
    let first_points : Array[Array[Double]] = []
    let first_values : Array[Double] = []
    let steps : Array[Double] = []
    let gradient = Array::make(n, 0.0)
    let hessian = [ for _ in 0..<n => Array::make(n, 0.0) ]
    for i in 0..<n {
      let axis = axes[i]
      let distance = radius * widths[axis]
      let first = current.copy()
      first[axis] = match domain {
        BoxDomain(_, _, _, _) => {
          let forward = hi[axis] - current[axis]
          let backward = current[axis] - lo[axis]
          if forward >= backward {
            current[axis] + distance.min(forward)
          } else {
            current[axis] - distance.min(backward)
          }
        }
        UnboundedDomain => current[axis] + distance
      }
      if !first[axis].is_finite() {
        raise OptimizeError::NumericalFailure("quadratic sample overflow")
      }
      let t1 = (first[axis] - current[axis]) / widths[axis]
      if t1 == 0.0 {
        return run.result(iteration, Stagnated)
      }
      let f1 = run.evaluate(first)
      if run.stop() is Some(reason) {
        return run.result(iteration, reason)
      }
      let second = current.copy()
      second[axis] = match domain {
        BoxDomain(_, _, _, _) => {
          let forward = hi[axis] - current[axis]
          let backward = current[axis] - lo[axis]
          if t1 > 0.0 && backward >= 0.5 * (first[axis] - current[axis]) {
            current[axis] - distance.min(backward)
          } else if t1 < 0.0 && forward >= 0.5 * (current[axis] - first[axis]) {
            current[axis] + distance.min(forward)
          } else {
            current[axis] + 0.5 * (first[axis] - current[axis])
          }
        }
        UnboundedDomain => current[axis] - distance
      }
      if !second[axis].is_finite() {
        raise OptimizeError::NumericalFailure("quadratic sample overflow")
      }
      let t2 = (second[axis] - current[axis]) / widths[axis]
      if t2 == 0.0 || t1 == t2 {
        return run.result(iteration, Stagnated)
      }
      let f2 = run.evaluate(second)
      if run.stop() is Some(reason) {
        return run.result(iteration, reason)
      }
      let slope1 = (f1 - current_value) / t1
      let slope2 = (f2 - current_value) / t2
      let curvature = 2.0 * ((slope1 - slope2) / (t1 - t2))
      gradient[i] = slope1 - 0.5 * curvature * t1
      hessian[i][i] = curvature
      first_points.push(first)
      first_values.push(f1)
      steps.push(t1)
    }
    for i in 0..<n {
      for j in (i + 1)..<n {
        let point = current.copy()
        point[axes[i]] = first_points[i][axes[i]]
        point[axes[j]] = first_points[j][axes[j]]
        let mixed = run.evaluate(point)
        if run.stop() is Some(reason) {
          return run.result(iteration, reason)
        }
        let curvature = (
            (mixed - first_values[i]) / steps[j] -
            (first_values[j] - current_value) / steps[j]
          ) /
          steps[i]
        hessian[i][j] = curvature
        hessian[j][i] = curvature
      }
    }
    if gradient.any(v => !v.is_finite()) ||
      hessian.any(row => row.any(v => !v.is_finite())) {
      raise OptimizeError::NumericalFailure("quadratic interpolation overflow")
    }
    let solution = @local.trust_region_subproblem(
      gradient[:],
      hessian[:],
      radius,
    )
    let trial = current.copy()
    let actual_step = Array::make(n, 0.0)
    for i in 0..<n {
      let axis = axes[i]
      trial[axis] = match domain {
        BoxDomain(_, _, _, _) =>
          crs_bounded_move(
            current[axis],
            solution.step[i] * widths[axis],
            lo[axis],
            hi[axis],
          )
        UnboundedDomain => current[axis] + solution.step[i]
      }
      if !trial[axis].is_finite() {
        raise OptimizeError::NumericalFailure("quadratic trial overflow")
      }
      actual_step[i] = (trial[axis] - current[axis]) / widths[axis]
    }
    if trial == current {
      radius *= 0.5
      continue
    }
    let mut model_change = 0.0
    for i in 0..<n {
      model_change += gradient[i] * actual_step[i]
      for j in 0..<n {
        model_change += 0.5 * actual_step[i] * hessian[i][j] * actual_step[j]
      }
    }
    if !model_change.is_finite() {
      raise OptimizeError::NumericalFailure("quadratic model overflow")
    }
    let trial_value = run.evaluate(trial)
    if run.stop() is Some(reason) {
      return run.result(iteration, reason)
    }
    let improvement = current_value - trial_value
    if !improvement.is_finite() {
      raise OptimizeError::NumericalFailure("objective improvement overflow")
    }
    let predicted = -model_change
    let ratio = if predicted > 0.0 { improvement / predicted } else { 0.0 }
    if improvement > 0.0 {
      current = trial
      current_value = trial_value
    }
    if ratio < 0.25 {
      radius *= 0.5
    } else if ratio > 0.75 {
      radius = (2.0 * radius).min(initial_step)
    }
  }
  run.result(max_iterations, MaxIterations)
}
