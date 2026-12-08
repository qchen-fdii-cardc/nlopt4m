///|
priv suberror PraxisStop {
  PraxisStop
}

///|
priv struct PraxisSample {
  coordinate : Double
  value : Double
}

///|
priv struct PraxisState {
  run : ValueSearch
  domain : QuadraticDomain
  axes : Array[Int32]
  mut x : Array[Double]
  mut value : Double
  directions : Array[Array[Double]]
  curvature : Array[Double]
  tolerance : Double
  mut step : Double
  mut iterations : Int32
}

///|
fn PraxisState::point(
  self : PraxisState,
  origin : ArrayView[Double],
  direction : ArrayView[Double],
  distance : Double,
) -> Array[Double] raise OptimizeError {
  let result = origin.mapi((i, value) => value + distance * direction[i])
  if result.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("principal-axis trial overflow")
  }
  match self.domain {
    BoxDomain(lower, upper, _, _) =>
      for i in 0..<result.length() {
        result[i] = result[i].clamp(min=lower[i], max=upper[i])
      }
    UnboundedDomain => ()
  }
  result
}

///|
fn PraxisState::evaluate(
  self : PraxisState,
  point : Array[Double],
) -> Double raise {
  let value = self.run.evaluate(point)
  if self.run.stop() is Some(_) {
    raise PraxisStop
  }
  value
}

///|
fn praxis_line_bounds(
  domain : QuadraticDomain,
  x : ArrayView[Double],
  direction : ArrayView[Double],
  step : Double,
) -> (Double, Double) {
  let mut lo = -step
  let mut hi = step
  if domain is BoxDomain(lower, upper, _, _) {
    for i in 0..<x.length() {
      let d = direction[i]
      if d > 0.0 {
        lo = lo.max((lower[i] - x[i]) / d)
        hi = hi.min((upper[i] - x[i]) / d)
      } else if d < 0.0 {
        lo = lo.max((upper[i] - x[i]) / d)
        hi = hi.min((lower[i] - x[i]) / d)
      }
    }
  }
  (lo, hi)
}

///|
fn praxis_curvature(
  samples : ArrayView[PraxisSample],
  best : Double,
  best_value : Double,
) -> Double? raise OptimizeError {
  let mut left : PraxisSample? = None
  let mut right : PraxisSample? = None
  for sample in samples {
    if sample.coordinate < best {
      if left is None ||
        (left is Some(previous) && sample.coordinate > previous.coordinate) {
        left = Some(sample)
      }
    } else if sample.coordinate > best {
      if right is None ||
        (right is Some(previous) && sample.coordinate < previous.coordinate) {
        right = Some(sample)
      }
    }
  }
  if left is Some(a) && right is Some(b) {
    let dl = best - a.coordinate
    let dr = b.coordinate - best
    let slope_left = (a.value - best_value) / dl
    let slope_right = (b.value - best_value) / dr
    let estimate = 2.0 * (slope_left + slope_right) / (dl + dr)
    if !slope_left.is_finite() ||
      !slope_right.is_finite() ||
      !estimate.is_finite() {
      raise OptimizeError::NumericalFailure("principal-axis curvature overflow")
    }
    if estimate > 1.0e-12 {
      return Some(estimate.min(1.0e12))
    }
  }
  None
}

///|
fn PraxisState::line(self : PraxisState, index : Int32) -> Double raise {
  let origin = self.x.copy()
  let before = self.value
  let direction = self.directions[index]
  let (lo, hi) = praxis_line_bounds(
    self.domain,
    origin[:],
    direction[:],
    self.step,
  )
  if lo >= hi {
    return 0.0
  }
  let samples : Array[PraxisSample] = [{ coordinate: 0.0, value: before, }]
  let result = @scalar.minimize_scalar(
    distance => {
      let point = self.point(origin[:], direction[:], distance)
      let value = self.evaluate(point)
      samples.push({ coordinate: distance, value, })
      value
    },
    lo,
    hi,
    absolute_tolerance=self.tolerance,
    relative_tolerance=0.0,
    max_iterations=100,
    max_evaluations=self.run.max_evaluations - self.run.evaluations,
    algorithm=Parabolic,
  )
  let best_distance = if result.value < before { result.x } else { 0.0 }
  let best_value = if result.value < before { result.value } else { before }
  if praxis_curvature(samples[:], best_distance, best_value) is Some(estimate) {
    self.curvature[index] = estimate
  }
  if best_distance != 0.0 {
    self.x = self.point(origin[:], direction[:], best_distance)
    self.value = best_value
  }
  before - self.value
}

///|
fn PraxisState::update_axes(self : PraxisState) -> Unit raise OptimizeError {
  let n = self.axes.length()
  let minimum = self.curvature.fold(init=self.curvature[0], (a, b) => a.min(b))
  let matrix = [
    for i in 0..<n => {
      [
        for j in 0..<n => {
          let mut sum = 0.0
          for k in 0..<n {
            sum += self.directions[k][self.axes[i]] *
              self.directions[k][self.axes[j]] *
              (minimum / self.curvature[k])
          }
          sum
        }
      ]
    }
  ]
  let (eigenvalues, eigenvectors) = @linalg.symmetric_eigen(matrix[:]) catch {
    error =>
      raise OptimizeError::NumericalFailure(
        "principal-axis eigensolve failed: \{Repr(error)}",
      )
  }
  for k in 0..<n {
    if eigenvalues[k] < -1.0e-10 {
      raise OptimizeError::NumericalFailure(
        "principal-axis matrix is not positive semidefinite",
      )
    }
    for i in 0..<self.x.length() {
      self.directions[k][i] = 0.0
    }
    for i in 0..<n {
      self.directions[k][self.axes[i]] = eigenvectors[i][k]
    }
    let eigenvalue = eigenvalues[k].max(1.0e-12)
    self.curvature[k] = (minimum / eigenvalue).clamp(min=1.0e-12, max=1.0e12)
  }
}

///|
fn PraxisState::curve(
  self : PraxisState,
  older : ArrayView[Double],
  previous : ArrayView[Double],
) -> Unit raise {
  let candidate = self.x.mapi((i, value) => {
    older[i] - 3.0 * previous[i] + 3.0 * value
  })
  if candidate.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("principal-axis curve overflow")
  }
  if self.domain is BoxDomain(lower, upper, _, _) {
    for i in 0..<candidate.length() {
      candidate[i] = candidate[i].clamp(min=lower[i], max=upper[i])
    }
  }
  if candidate != self.x && candidate != previous.to_owned() {
    let value = self.evaluate(candidate)
    if value < self.value {
      self.x = candidate
      self.value = value
    }
  }
}

///|
fn PraxisState::sweep(self : PraxisState, older : Array[Double]?) -> Unit raise {
  let origin = self.x.copy()
  let before = self.value
  let mut largest = 0
  let mut improvement = 0.0
  for i in 0..<self.directions.length() {
    let change = self.line(i)
    if change > improvement {
      improvement = change
      largest = i
    }
  }
  let displacement = self.x.mapi((i, value) => value - origin[i])
  let length = @linalg.gradient_norm(displacement[:])
  if !length.is_finite() {
    raise OptimizeError::NumericalFailure(
      "principal-axis displacement overflow",
    )
  }
  if length > self.tolerance {
    self.directions[largest] = displacement.map(value => value / length)
    self.curvature[largest] = 1.0
    let _ = self.line(largest)
  }
  if older is Some(point) {
    self.curve(point[:], origin[:])
  }
  self.update_axes()
  let progress = self.x.mapi((i, value) => value - origin[i])
  if @linalg.gradient_norm(progress[:]) <= self.tolerance &&
    (before - self.value).abs() <= self.tolerance * (1.0 + before.abs()) {
    self.step *= 0.5
  }
}

///|
fn praxis_search(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  domain : QuadraticDomain,
  axes : Array[Int32],
  initial_step : Double,
  step_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
) -> SearchSolution raise {
  if initial.is_empty() ||
    initial.any(value => !value.is_finite()) ||
    !initial_step.is_finite() ||
    initial_step <= 0.0 ||
    !step_tolerance.is_finite() ||
    step_tolerance <= 0.0 {
    raise OptimizeError::InvalidInput("invalid principal-axis options")
  }
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let x = initial.to_owned()
  let value = value_only(objective, x[:])
  let run : ValueSearch = {
    objective,
    max_evaluations,
    target_value,
    best: x.copy(),
    best_value: value,
    evaluations: 1,
    observer: None,
    cancelled: false,
  }
  if run.stop() is Some(reason) {
    return run.result(0, reason)
  }
  if axes.is_empty() {
    return run.result(0, Stagnated)
  }
  let directions = [
    for axis in axes => {
      [
        for i in 0..<x.length() => if i == axis { 1.0 } else { 0.0 }
      ]
    }
  ]
  let state : PraxisState = {
    run,
    domain,
    axes,
    x,
    value,
    directions,
    curvature: Array::make(axes.length(), 1.0),
    tolerance: step_tolerance,
    step: initial_step,
    iterations: 0,
  }
  let mut previous : Array[Double]? = None
  while state.iterations < max_iterations && state.step > step_tolerance {
    let current = state.x.copy()
    state.sweep(previous) catch {
      PraxisStop =>
        if run.stop() is Some(reason) {
          return run.result(state.iterations, reason)
        } else {
          raise OptimizeError::NumericalFailure(
            "principal-axis stop without reason",
          )
        }
      error => raise error
    }
    previous = Some(current)
    state.iterations += 1
  }
  run.result(
    state.iterations,
    if state.iterations >= max_iterations {
      MaxIterations
    } else {
      Stagnated
    },
  )
}
