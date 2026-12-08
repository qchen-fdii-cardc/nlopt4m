// Interval characteristics and trial selection are adapted from NLopt
// 2.11.0 src/algs/ags/solver.cc, Copyright (c) 2018 Sovrasov V. The MIT
// license notice for this derivative is reproduced in ags_evolvent.mbt.

///|
/// Result of an indexed space-filling-curve search.
/// `value` is present only when a feasible point was evaluated.
#derive(Debug)
pub(all) struct AgsSolution {
  x : Array[Double]
  value : Double?
  feasible : Bool
  first_violated : Int32?
  violation : Double
  iterations : Int32
  trials : Int32
  objective_evaluations : Int32
  constraint_evaluations : Int32
  termination : SearchTermination
}

///|
priv struct AgsTrial {
  coordinate : Double
  x : Array[Double]
  values : Array[Double]
  index : Int32
}

///|
priv struct AgsRun {
  objective : (ArrayView[Double]) -> Double raise
  constraints : ArrayView[(ArrayView[Double]) -> Double raise]
  lower : Array[Double]
  widths : Array[Double]
  axes : Array[Int32]
  density : Int32
  tolerance : Double
  max_evaluations : Int32
  target_value : Double?
  mut best : AgsTrial?
  mut trials : Int32
  mut objective_evaluations : Int32
  mut constraint_evaluations : Int32
}

///|
fn AgsRun::evaluate(self : AgsRun, coordinate : Double) -> AgsTrial raise {
  let image = ags_evolvent(coordinate, self.axes.length(), self.density)
  let x = self.lower.copy()
  for i in 0..<self.axes.length() {
    let axis = self.axes[i]
    x[axis] = self.lower[axis] + self.widths[axis] * image[i]
  }
  let values = Array::make(self.constraints.length() + 1, 0.0)
  let mut index = 0
  self.trials += 1
  while index < self.constraints.length() {
    self.constraint_evaluations += 1
    let value = self.constraints[index](x[:])
    if !value.is_finite() {
      raise OptimizeError::InvalidEvaluation("non-finite AGS constraint")
    }
    let residual = -value - self.tolerance
    if !residual.is_finite() {
      raise OptimizeError::NumericalFailure("AGS constraint residual overflow")
    }
    values[index] = residual
    if residual > 0.0 {
      break
    }
    index += 1
  }
  if index == self.constraints.length() {
    self.objective_evaluations += 1
    values[index] = value_only(self.objective, x[:])
  }
  let trial : AgsTrial = { coordinate, x, values, index, }
  if (match self.best {
      None => true
      Some(best) =>
        index > best.index ||
        (index == best.index && values[index] < best.values[index])
    }) {
    self.best = Some(trial)
  }
  trial
}

///|
fn AgsRun::stop(self : AgsRun) -> SearchTermination? {
  if self.best is Some(best) &&
    best.index == self.constraints.length() &&
    self.target_value is Some(target) &&
    best.values[best.index] <= target {
    Some(TargetReached)
  } else if self.trials >= self.max_evaluations {
    Some(MaxEvaluations)
  } else {
    None
  }
}

///|
fn AgsRun::result(
  self : AgsRun,
  iterations : Int32,
  termination : SearchTermination,
) -> AgsSolution raise OptimizeError {
  guard self.best is Some(best) else {
    raise OptimizeError::NumericalFailure("AGS has no evaluated trial")
  }
  let feasible = best.index == self.constraints.length()
  {
    x: best.x.copy(),
    value: if feasible {
      Some(best.values[best.index])
    } else {
      None
    },
    feasible,
    first_violated: if feasible {
      None
    } else {
      Some(best.index)
    },
    violation: if feasible {
      0.0
    } else {
      best.values[best.index]
    },
    iterations,
    trials: self.trials,
    objective_evaluations: self.objective_evaluations,
    constraint_evaluations: self.constraint_evaluations,
    termination,
  }
}

///|
fn ags_update_holder(
  trial : AgsTrial,
  previous : ArrayView[AgsTrial],
  estimates : Array[Double],
  observed : Array[Bool],
  dimension : Int32,
) -> Unit raise OptimizeError {
  for other in previous {
    let distance = @math.pow(
      (trial.coordinate - other.coordinate).abs(),
      1.0 / dimension.to_double(),
    )
    if distance <= 0.0 || !distance.is_finite() {
      raise OptimizeError::NumericalFailure("AGS interval is not representable")
    }
    for i in 0..<=trial.index.min(other.index) {
      let slope = (trial.values[i] - other.values[i]).abs() / distance
      if !slope.is_finite() {
        raise OptimizeError::NumericalFailure("AGS Holder estimate overflow")
      }
      if slope > 1.0e-12 {
        estimates[i] = if observed[i] { estimates[i].max(slope) } else { slope }
        observed[i] = true
      }
    }
  }
}

///|
fn ags_characteristic(
  left : AgsTrial,
  right : AgsTrial,
  estimates : ArrayView[Double],
  levels : ArrayView[Double],
  reliability : Double,
  dimension : Int32,
) -> Double raise OptimizeError {
  let delta = @math.pow(
    right.coordinate - left.coordinate,
    1.0 / dimension.to_double(),
  )
  let scale_index = left.index.max(right.index)
  let scale = reliability * estimates[scale_index]
  if !scale.is_finite() {
    raise OptimizeError::NumericalFailure("AGS reliability scale overflow")
  }
  let value = if left.index == right.index {
    let i = left.index
    let difference = (right.values[i] - left.values[i]) / scale
    delta +
    difference * difference / delta -
    2.0 *
    (
      (right.values[i] - levels[i]) / scale +
      (left.values[i] - levels[i]) / scale
    )
  } else {
    let higher = if left.index > right.index { left } else { right }
    let i = higher.index
    2.0 * delta - 4.0 * ((higher.values[i] - levels[i]) / scale)
  }
  if delta <= 0.0 || !delta.is_finite() || !value.is_finite() {
    raise OptimizeError::NumericalFailure("AGS characteristic overflow")
  }
  value
}

///|
fn ags_next_coordinate(
  left : AgsTrial,
  right : AgsTrial,
  estimates : ArrayView[Double],
  reliability : Double,
  dimension : Int32,
) -> Double raise OptimizeError {
  let midpoint = left.coordinate + 0.5 * (right.coordinate - left.coordinate)
  let mut candidate = midpoint
  if left.index == right.index {
    let difference = right.values[left.index] - left.values[left.index]
    let shift = @math.pow(
        difference.abs() / estimates[left.index],
        dimension.to_double(),
      ) /
      (2.0 * reliability)
    if !difference.is_finite() || !shift.is_finite() {
      raise OptimizeError::NumericalFailure("AGS trial coordinate overflow")
    }
    candidate = if difference > 0.0 {
      midpoint - shift
    } else {
      midpoint + shift
    }
  }
  if candidate <= left.coordinate || candidate >= right.coordinate {
    candidate = midpoint
  }
  candidate
}

///|
/// Indexed global search over a finite box using a space-filling curve and
/// adaptive Hölder estimates. Inequality callbacks use `g(x)>=0`, and are
/// evaluated in order; the objective is evaluated only after all constraints
/// pass. This permits later callbacks to be undefined outside their domain.
///
/// The trial budget includes infeasible points; objective and constraint
/// callback counts are reported separately. If no feasible point is found,
/// `value` is `None` and the result identifies the first violated constraint
/// of the best indexed trial; `violation` is that constraint's excess beyond
/// tolerance, not the total violation. Only feasible points satisfy
/// `target_value`. The initial endpoint evaluations do not count as iterations.
///
/// At most five non-fixed dimensions are supported. The finite curve density
/// limits spatial resolution. This independent sequential AGS variant has
/// different initialization and stopping rules from NLopt AGS; it does not
/// guarantee global optimality.
///
/// ```mbt check
/// test {
///   let result = @search.ags(
///     x => x[0] * x[0],
///     [x => x[0] - 0.5],
///     [0.0],
///     [1.0],
///     target_value=0.26,
///   )
///   assert_true(result.feasible)
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn ags(
  objective : (ArrayView[Double]) -> Double raise,
  constraints : ArrayView[(ArrayView[Double]) -> Double raise],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  curve_density~ : Int32 = 10,
  reliability~ : Double = 2.3,
  constraint_tolerance~ : Double = 0.0,
  interval_tolerance~ : Double = 1.0e-8,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> AgsSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  if curve_density < 3 ||
    curve_density > 10 ||
    !reliability.is_finite() ||
    reliability <= 1.0 ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 ||
    !interval_tolerance.is_finite() ||
    interval_tolerance <= 0.0 {
    raise OptimizeError::InvalidInput("invalid AGS options")
  }
  let (lo, _, widths) = validate_box(lower, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.length() > 5 {
    raise OptimizeError::InvalidInput(
      "AGS supports at most five free dimensions",
    )
  }
  let run : AgsRun = {
    objective,
    constraints,
    lower: lo,
    widths,
    axes,
    density: curve_density,
    tolerance: constraint_tolerance,
    max_evaluations,
    target_value,
    best: None,
    trials: 0,
    objective_evaluations: 0,
    constraint_evaluations: 0,
  }
  let first = run.evaluate(0.0)
  if run.stop() is Some(reason) {
    return run.result(0, reason)
  }
  if axes.is_empty() {
    return run.result(0, Stagnated)
  }
  if max_iterations == 0 {
    return run.result(0, MaxIterations)
  }
  let samples : Array[AgsTrial] = [first]
  let estimates = Array::make(constraints.length() + 1, 1.0)
  let observed = Array::make(constraints.length() + 1, false)
  let second = run.evaluate(1.0)
  ags_update_holder(second, samples[:], estimates, observed, axes.length())
  samples.push(second)
  if run.stop() is Some(reason) {
    return run.result(0, reason)
  }
  for iteration in 0..<max_iterations {
    guard run.best is Some(best) else {
      raise OptimizeError::NumericalFailure("AGS has no evaluated trial")
    }
    let levels = [
      for i in 0..<=constraints.length() => {
        if i < best.index {
          -0.01 * estimates[i]
        } else if i == best.index {
          best.values[i]
        } else {
          0.0
        }
      }
    ]
    let mut selected = 0
    let mut maximum = ags_characteristic(
      samples[0],
      samples[1],
      estimates[:],
      levels[:],
      reliability,
      axes.length(),
    )
    for i in 1..<(samples.length() - 1) {
      let value = ags_characteristic(
        samples[i],
        samples[i + 1],
        estimates[:],
        levels[:],
        reliability,
        axes.length(),
      )
      if value > maximum {
        selected = i
        maximum = value
      }
    }
    let left = samples[selected]
    let right = samples[selected + 1]
    let delta = @math.pow(
      right.coordinate - left.coordinate,
      1.0 / axes.length().to_double(),
    )
    if delta <= interval_tolerance {
      return run.result(iteration, Stagnated)
    }
    let coordinate = ags_next_coordinate(
      left,
      right,
      estimates[:],
      reliability,
      axes.length(),
    )
    if coordinate <= left.coordinate || coordinate >= right.coordinate {
      return run.result(iteration, Stagnated)
    }
    let trial = run.evaluate(coordinate)
    ags_update_holder(trial, samples[:], estimates, observed, axes.length())
    samples.push(trial)
    samples.sort_by((a, b) => a.coordinate.compare(b.coordinate))
    if run.stop() is Some(reason) {
      return run.result(iteration + 1, reason)
    }
  }
  run.result(max_iterations, MaxIterations)
}
