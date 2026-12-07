///|
/// A bounded derivative-free constrained search result. `violation` is the
/// Euclidean norm of constraint residuals beyond `constraint_tolerance`.
#derive(Debug)
pub(all) struct CobylaSolution {
  x : Array[Double]
  value : Double
  violation : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : SearchTermination
}

///|
/// A completed objective and constraint evaluation.
#derive(Debug)
pub(all) struct CobylaEvent {
  x : Array[Double]
  value : Double
  violation : Double
  best_value : Double
  best_violation : Double
  evaluations : Int32
}

///|
priv struct CobylaPoint {
  x : Array[Double]
  state : ValueConstraints
  violation : Double
}

///|
priv struct CobylaRun {
  objective : (ArrayView[Double]) -> ValueConstraints raise
  tolerance : Double
  target_value : Double?
  max_evaluations : Int32
  observer : ((CobylaEvent) -> SearchControl raise)?
  mut best : CobylaPoint
  mut evaluations : Int32
  mut cancelled : Bool
}

///|
fn CobylaRun::observe(self : CobylaRun, point : CobylaPoint) -> Unit raise {
  if self.observer is Some(observer) &&
    observer({
      x: point.x.copy(),
      value: point.state.value,
      violation: point.violation,
      best_value: self.best.state.value,
      best_violation: self.best.violation,
      evaluations: self.evaluations,
    })
    is Stop {
    self.cancelled = true
  }
}

///|
fn CobylaRun::evaluate(
  self : CobylaRun,
  x : Array[Double],
) -> CobylaPoint raise {
  let counts = (
    self.best.state.equalities.length(),
    self.best.state.inequalities.length(),
  )
  let (state, violation) = checked_value_constraints(
    self.objective,
    x[:],
    self.tolerance,
    Some(counts),
  )
  let point : CobylaPoint = { x, state, violation, }
  self.evaluations += 1
  let best = self.best
  if constrained_value_better(
      state.value,
      violation,
      best.state.value,
      best.violation,
    ) {
    self.best = point
  }
  self.observe(point)
  point
}

///|
fn CobylaRun::stop(self : CobylaRun) -> SearchTermination? {
  if self.cancelled {
    Some(Cancelled)
  } else if self.best.violation == 0.0 &&
    self.target_value is Some(target) &&
    self.best.state.value <= target {
    Some(TargetReached)
  } else if self.evaluations >= self.max_evaluations {
    Some(MaxEvaluations)
  } else {
    None
  }
}

///|
fn CobylaRun::result(
  self : CobylaRun,
  iterations : Int32,
  termination : SearchTermination,
) -> CobylaSolution {
  {
    x: self.best.x.copy(),
    value: self.best.state.value,
    violation: self.best.violation,
    feasible: self.best.violation == 0.0,
    iterations,
    evaluations: self.evaluations,
    termination,
  }
}

///|
fn cobyla_max_violation(
  state : ValueConstraints,
  tolerance : Double,
  equality_scales : ArrayView[Double],
  inequality_scales : ArrayView[Double],
) -> Double {
  let mut result = 0.0
  for i, value in state.equalities {
    result = result.max(
      (value.abs() / equality_scales[i] - tolerance / equality_scales[i]).max(
        0.0,
      ),
    )
  }
  for i, value in state.inequalities {
    result = result.max(
      (-value / inequality_scales[i] - tolerance / inequality_scales[i]).max(
        0.0,
      ),
    )
  }
  result
}

///|
fn cobyla_merit(
  point : CobylaPoint,
  tolerance : Double,
  penalty : Double,
  equality_scales : ArrayView[Double],
  inequality_scales : ArrayView[Double],
) -> Double raise OptimizeError {
  let merit = point.state.value +
    penalty *
    cobyla_max_violation(
      point.state,
      tolerance,
      equality_scales,
      inequality_scales,
    )
  if !merit.is_finite() {
    raise OptimizeError::NumericalFailure("constrained search merit overflow")
  }
  merit
}

///|
priv struct CobylaStep {
  direction : Array[Double]
  penalty : Double
  equality_scales : Array[Double]
  inequality_scales : Array[Double]
}

///|
fn cobyla_scale(
  row : ArrayView[Double],
  value : Double,
  tolerance : Double,
) -> Double {
  let mut scale = value.abs().max(tolerance)
  for coefficient in row {
    scale = scale.max(coefficient.abs())
  }
  if scale == 0.0 {
    1.0
  } else {
    scale
  }
}

///|
fn cobyla_subproblem(
  current : CobylaPoint,
  probes : ArrayView[CobylaPoint],
  axes : ArrayView[Int32],
  widths : ArrayView[Double],
  lower : ArrayView[Double],
  radius : Double,
  tolerance : Double,
) -> CobylaStep raise {
  let n = axes.length()
  let delta = axes.mapi((i, axis) => {
    (probes[i].x[axis] - current.x[axis]) / widths[axis]
  })
  let gradient = [
    for i in 0..<n => (probes[i].state.value - current.state.value) / delta[i]
  ]
  if gradient.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("objective interpolation overflow")
  }
  let mut largest_gradient = 0.0
  for value in gradient {
    largest_gradient = largest_gradient.max(value.abs())
  }
  let penalty = (10.0 * largest_gradient).max(10.0)
  if !penalty.is_finite() {
    raise OptimizeError::NumericalFailure("constraint penalty overflow")
  }
  let rows : Array[Array[Double]] = []
  let rhs : Array[Double] = []
  let equality_scales : Array[Double] = []
  let inequality_scales : Array[Double] = []
  for k in 0..<current.state.inequalities.length() {
    let coefficients = [
      for i in 0..<n => {
        (probes[i].state.inequalities[k] - current.state.inequalities[k]) /
        delta[i]
      }
    ]
    let scale = cobyla_scale(
      coefficients[:],
      current.state.inequalities[k],
      tolerance,
    )
    inequality_scales.push(scale)
    let row = coefficients.map(value => value / scale)
    row.push(1.0)
    rows.push(row)
    rhs.push(-tolerance / scale - current.state.inequalities[k] / scale)
  }
  for k in 0..<current.state.equalities.length() {
    let coefficients = [
      for i in 0..<n => {
        (probes[i].state.equalities[k] - current.state.equalities[k]) / delta[i]
      }
    ]
    let scale = cobyla_scale(
      coefficients[:],
      current.state.equalities[k],
      tolerance,
    )
    equality_scales.push(scale)
    let row = coefficients.map(value => value / scale)
    let opposite = row.map(value => -value)
    row.push(1.0)
    opposite.push(1.0)
    rows.push(row)
    rhs.push(-tolerance / scale - current.state.equalities[k] / scale)
    rows.push(opposite)
    rhs.push(-tolerance / scale + current.state.equalities[k] / scale)
  }
  for i in 0..<n {
    let position = (current.x[axes[i]] - lower[axes[i]]) / widths[axes[i]]
    rows.push([ for j in 0..<=n => if j == i { 1.0 } else { 0.0 } ])
    rhs.push((-position).max(-radius))
    rows.push([ for j in 0..<=n => if j == i { -1.0 } else { 0.0 } ])
    rhs.push((position - 1.0).max(-radius))
  }
  rows.push([ for j in 0..<=n => if j == n { 1.0 } else { 0.0 } ])
  rhs.push(0.0)
  if rhs.any(value => !value.is_finite()) ||
    rows.any(row => row.any(value => !value.is_finite())) {
    raise OptimizeError::NumericalFailure("constraint interpolation overflow")
  }
  let hessian = [
    for i in 0..<=n => [ for j in 0..<=n => if i == j { 0.01 } else { 0.0 } ]
  ]
  let linear = gradient.copy()
  linear.push(penalty)
  let initial = Array::make(n + 1, 0.0)
  initial[n] = cobyla_max_violation(
    current.state,
    tolerance,
    equality_scales[:],
    inequality_scales[:],
  )
  let solution = @constrained.quadratic_minimize(
    hessian[:],
    linear[:],
    [],
    [],
    rows[:],
    rhs[:],
    initial[:],
    tolerance=1.0e-9,
  )
  if !(solution.solution.termination is KktTolerance) {
    raise OptimizeError::NumericalFailure(
      "constrained trust-region subproblem did not converge",
    )
  }
  {
    direction: solution.solution.x[:n].to_owned(),
    penalty,
    equality_scales,
    inequality_scales,
  }
}

///|
/// A COBYLA-style derivative-free constrained trust-region search.
/// Each iteration interpolates linear objective and constraint models on
/// coordinate simplex points, then solves a regularized elastic linearized
/// subproblem inside box-shaped normalized trust bounds. Unlike NLopt's
/// COBYLA, this method rebuilds the simplex every iteration and uses a
/// quadratic subproblem and a maximum-violation merit function.
///
/// The callback supplies `h(x)=0` and `g(x)>=0`, with constant constraint
/// counts. Targets apply only to feasible points. Returned points include
/// partially completed model construction; cancellation takes precedence
/// over the target and evaluation budget. `Stagnated` is not a certificate.
///
/// ```mbt check
/// test {
///   let result = @search.cobyla(
///     x => { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], },
///     [0.8],
///     [0.0],
///     [1.0],
///     target_value=0.251,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn cobyla(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step~ : Double = 0.1,
  step_tolerance~ : Double = 1.0e-8,
  constraint_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  observer? : (CobylaEvent) -> SearchControl raise,
) -> CobylaSolution raise {
  validate_search_options(
    initial_step, step_tolerance, max_iterations, max_evaluations, target_value,
  )
  if !constraint_tolerance.is_finite() || constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid constraint tolerance")
  }
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let start = initial.to_owned()
  let (state, violation) = checked_value_constraints(
    objective,
    start[:],
    constraint_tolerance,
    None,
  )
  let first : CobylaPoint = { x: start, state, violation, }
  let run : CobylaRun = {
    objective,
    tolerance: constraint_tolerance,
    target_value,
    max_evaluations,
    observer,
    best: first,
    evaluations: 1,
    cancelled: false,
  }
  run.observe(first)
  if run.stop() is Some(reason) {
    return run.result(0, reason)
  }
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.is_empty() {
    return run.result(0, Stagnated)
  }
  let mut current = first
  let mut radius = initial_step
  for iteration in 0..<max_iterations {
    if radius <= step_tolerance {
      return run.result(iteration, Stagnated)
    }
    let probes : Array[CobylaPoint] = []
    for axis in axes {
      let forward = hi[axis] - current.x[axis]
      let backward = current.x[axis] - lo[axis]
      let distance = radius * widths[axis]
      let point = current.x.copy()
      point[axis] = if forward >= backward {
        current.x[axis] + distance.min(forward)
      } else {
        current.x[axis] - distance.min(backward)
      }
      if point[axis] == current.x[axis] {
        return run.result(iteration, Stagnated)
      }
      probes.push(run.evaluate(point))
      if run.stop() is Some(reason) {
        return run.result(iteration, reason)
      }
    }
    let model = cobyla_subproblem(
      current,
      probes[:],
      axes[:],
      widths[:],
      lo[:],
      radius,
      constraint_tolerance,
    )
    let trial_x = current.x.copy()
    let mut norm = 0.0
    for i in 0..<axes.length() {
      let axis = axes[i]
      let step = model.direction[i].clamp(min=-radius, max=radius)
      norm = norm.max(step.abs())
      trial_x[axis] = crs_bounded_move(
        current.x[axis],
        step * widths[axis],
        lo[axis],
        hi[axis],
      )
    }
    if trial_x == current.x {
      radius *= 0.5
      continue
    }
    let trial = run.evaluate(trial_x)
    if run.stop() is Some(reason) {
      return run.result(iteration, reason)
    }
    if cobyla_merit(
        trial,
        constraint_tolerance,
        model.penalty,
        model.equality_scales[:],
        model.inequality_scales[:],
      ) <
      cobyla_merit(
        current,
        constraint_tolerance,
        model.penalty,
        model.equality_scales[:],
        model.inequality_scales[:],
      ) {
      current = trial
      if norm < 0.1 * radius {
        radius *= 0.5
      }
    } else {
      radius *= 0.5
    }
  }
  run.result(max_iterations, MaxIterations)
}
