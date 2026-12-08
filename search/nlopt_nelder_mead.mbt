// Adapted from NLopt 2.11.0 src/algs/neldermead/nldrmd.c.
// Copyright (c) 2007-2014 Massachusetts Institute of Technology
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

///|
/// Why an NLopt-derived simplex search stopped.
#derive(Debug, Eq)
pub(all) enum NloptSimplexTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
}

///|
/// Best point evaluated by an NLopt-derived simplex search.
#derive(Debug)
pub(all) struct NloptSimplexSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  termination : NloptSimplexTermination
}

///|
priv suberror NloptSimplexStop {
  NloptSimplexStop
}

///|
priv suberror NloptSimplexInitialFailure {
  NloptSimplexInitialFailure
}

///|
priv struct NloptSimplexRun {
  objective : (ArrayView[Double]) -> Double raise
  lower : Array[Double]
  upper : Array[Double]
  axes : Array[Int32]
  max_evaluations : Int32
  target_value : Double?
  step_tolerance : @common.Tolerance?
  value_tolerance : @common.Tolerance?
  absolute_step_tolerances : Array[Double]?
  step_weights : Array[Double]?
  mut best : Array[Double]
  mut best_value : Double
  mut evaluations : Int32
  mut iterations : Int32
  mut termination : NloptSimplexTermination
  mut value_spread : Double
}

///|
fn NloptSimplexRun::evaluate(
  self : NloptSimplexRun,
  x : Array[Double],
) -> Double raise {
  let value = value_only(self.objective, x[:])
  if self.evaluations == 0 || value <= self.best_value {
    self.best = x.copy()
    self.best_value = value
  }
  self.evaluations += 1
  if self.target_value is Some(target) && value < target {
    self.termination = StopValue
    raise NloptSimplexStop
  }
  if self.evaluations >= self.max_evaluations {
    self.termination = EvaluationLimit
    raise NloptSimplexStop
  }
  value
}

///|
fn nlopt_simplex_close(a : Double, b : Double) -> Bool {
  (a - b).abs() <= 1.0e-13 * a.abs() + 1.0e-13 * b.abs()
}

///|
fn NloptSimplexRun::reflect(
  self : NloptSimplexRun,
  center : ArrayView[Double],
  old : ArrayView[Double],
  scale : Double,
) -> Array[Double]? raise OptimizeError {
  let point = center.to_owned()
  let mut equal_center = true
  let mut equal_old = true
  for i in self.axes {
    let coordinate = center[i] + scale * (center[i] - old[i])
    if coordinate.is_nan() {
      raise OptimizeError::NumericalFailure("simplex reflection overflow")
    }
    let coordinate = coordinate.clamp(min=self.lower[i], max=self.upper[i])
    if !coordinate.is_finite() {
      raise OptimizeError::NumericalFailure("simplex reflection overflow")
    }
    point[i] = coordinate
    equal_center = equal_center && nlopt_simplex_close(coordinate, center[i])
    equal_old = equal_old && nlopt_simplex_close(coordinate, old[i])
  }
  if equal_center || equal_old {
    None
  } else {
    Some(point)
  }
}

///|
fn NloptSimplexRun::run(
  self : NloptSimplexRun,
  initial_step : ArrayView[Double],
  max_iterations : Int32,
  initial_value : Double?,
  simplex_reduction : Double,
) -> Unit raise {
  let start = self.best.copy()
  if self.axes.is_empty() {
    self.best_value = value_only(self.objective, start[:])
    self.evaluations = 1
    self.termination = FixedDomain
    return
  }
  let first = match initial_value {
    Some(value) => value
    None => self.evaluate(start)
  }
  let vertices : Array[SimplexVertex] = [{ x: start, value: first, }]
  if max_iterations == 0 {
    self.termination = IterationLimit
    return
  }
  for axis in self.axes {
    let point = self.best.copy()
    let base = point[axis]
    let step = initial_step[axis]
    point[axis] += step
    if point[axis] > self.upper[axis] {
      point[axis] = if self.upper[axis] - base > step.abs() * 0.1 {
        self.upper[axis]
      } else {
        base - step.abs()
      }
    }
    if point[axis] < self.lower[axis] {
      point[axis] = if base - self.lower[axis] > step.abs() * 0.1 {
        self.lower[axis]
      } else {
        let opposite = base + step.abs()
        if opposite > self.upper[axis] {
          let farthest = if self.upper[axis] - base > base - self.lower[axis] {
            self.upper[axis]
          } else {
            self.lower[axis]
          }
          0.5 * (farthest + base)
        } else {
          opposite
        }
      }
    }
    if !point[axis].is_finite() {
      raise OptimizeError::NumericalFailure("simplex initial step overflow")
    }
    if nlopt_simplex_close(point[axis], base) {
      if simplex_reduction > 0.0 {
        raise NloptSimplexInitialFailure
      }
      raise OptimizeError::InvalidInput("simplex initial step is too small")
    }
    let value = self.evaluate(point)
    vertices.push({ x: point, value, })
  }
  let n = self.axes.length()
  let mut initial_diameter = 0.0
  for ;; {
    if self.iterations >= max_iterations {
      self.termination = IterationLimit
      return
    }
    let order = [ for i in 0..<=n => i ]
    order.sort_by((a, b) => {
      let cmp = vertices[a].value.compare(vertices[b].value)
      if cmp == 0 {
        a.compare(b)
      } else {
        cmp
      }
    })
    let best = vertices[order[0]]
    let high_index = order[n]
    let worst = vertices[high_index]
    self.value_spread = worst.value - best.value
    if simplex_reduction > 0.0 {
      let mut diameter = 0.0
      for axis in self.axes {
        diameter += (best.x[axis] - worst.x[axis]).abs()
      }
      if !diameter.is_finite() {
        raise OptimizeError::NumericalFailure("simplex diameter overflow")
      }
      if initial_diameter == 0.0 {
        initial_diameter = diameter
      }
      if diameter < simplex_reduction * initial_diameter {
        self.termination = ParameterTolerance
        return
      }
    }
    if simplex_reduction <= 0.0 && self.value_tolerance is Some(tolerance) {
      let difference = (worst.value - best.value).abs()
      if !difference.is_finite() {
        raise OptimizeError::NumericalFailure(
          "simplex value tolerance overflow",
        )
      }
      if difference < tolerance.absolute ||
        difference <
        tolerance.relative * (best.value.abs() * 0.5 + worst.value.abs() * 0.5) ||
        (tolerance.relative > 0.0 && best.value == worst.value) {
        self.termination = FunctionTolerance
        return
      }
    }
    let center = start.copy()
    for axis in self.axes {
      let mut sum = 0.0
      for i in 0..<=n {
        if i != high_index {
          sum += vertices[i].x[axis]
        }
      }
      center[axis] = sum / n.to_double()
      if !center[axis].is_finite() {
        raise OptimizeError::NumericalFailure("simplex centroid overflow")
      }
    }
    if simplex_reduction <= 0.0 &&
      (
        self.step_tolerance is Some(_) ||
        self.absolute_step_tolerances is Some(_)
      ) {
      let relative = match self.step_tolerance {
        Some(tolerance) => tolerance.relative
        None => 0.0
      }
      let common_absolute = match self.step_tolerance {
        Some(tolerance) => tolerance.absolute
        None => 0.0
      }
      let mut norm = 0.0
      let mut radius = 0.0
      let mut absolute_reached = common_absolute > 0.0 ||
        self.absolute_step_tolerances is Some(_)
      for axis in self.axes {
        let mut extent = 0.0
        for vertex in vertices {
          extent = extent.max((vertex.x[axis] - center[axis]).abs())
        }
        let trial = center[axis] + extent
        let delta = (center[axis] - trial).abs()
        let weight = match self.step_weights {
          Some(weights) => weights[axis]
          None => 1.0
        }
        let absolute = match self.absolute_step_tolerances {
          Some(tolerances) => tolerances[axis]
          None => common_absolute
        }
        norm += weight * center[axis].abs()
        radius += weight * delta
        if delta >= absolute {
          absolute_reached = false
        }
      }
      if !norm.is_finite() || !radius.is_finite() {
        raise OptimizeError::NumericalFailure("simplex step tolerance overflow")
      }
      if radius < relative * norm || absolute_reached {
        self.termination = ParameterTolerance
        return
      }
    }
    guard self.reflect(center[:], worst.x[:], 1.0) is Some(reflected) else {
      self.termination = ParameterTolerance
      return
    }
    let reflected_value = self.evaluate(reflected)
    if reflected_value < best.value {
      guard self.reflect(center[:], worst.x[:], 2.0) is Some(expanded) else {
        self.termination = ParameterTolerance
        return
      }
      let expanded_value = self.evaluate(expanded)
      vertices[high_index] = if expanded_value < reflected_value {
        { x: expanded, value: expanded_value, }
      } else {
        { x: reflected, value: reflected_value, }
      }
    } else if reflected_value < vertices[order[n - 1]].value {
      vertices[high_index] = { x: reflected, value: reflected_value, }
    } else {
      let scale = if worst.value <= reflected_value { -0.5 } else { 0.5 }
      guard self.reflect(center[:], worst.x[:], scale) is Some(contracted) else {
        self.termination = ParameterTolerance
        return
      }
      let contracted_value = self.evaluate(contracted)
      if contracted_value < reflected_value && contracted_value < worst.value {
        vertices[high_index] = { x: contracted, value: contracted_value, }
      } else {
        for i in 0..<=n {
          if i != order[0] {
            guard self.reflect(best.x[:], vertices[i].x[:], -0.5) is Some(point) else {
              self.termination = ParameterTolerance
              return
            }
            let value = self.evaluate(point)
            vertices[i] = { x: point, value, }
          }
        }
      }
    }
    self.iterations += 1
  }
}

///|
fn nlopt_simplex_axes(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step : ArrayView[Double],
) -> Array[Int32] raise OptimizeError {
  let n = initial.length()
  if n == 0 ||
    lower.length() != n ||
    upper.length() != n ||
    initial_step.length() != n {
    raise OptimizeError::InvalidInput("simplex dimensions must match")
  }
  let axes = []
  for i in 0..<n {
    if !initial[i].is_finite() ||
      lower[i].is_nan() ||
      upper[i].is_nan() ||
      lower[i] > initial[i] ||
      initial[i] > upper[i] ||
      !initial_step[i].is_finite() ||
      initial_step[i] == 0.0 {
      raise OptimizeError::InvalidInput(
        "invalid simplex bounds or initial step",
      )
    }
    if lower[i] < upper[i] {
      axes.push(i)
    }
  }
  axes
}

///|
fn nlopt_simplex_validate_tolerances(
  n : Int32,
  step_tolerance : @common.Tolerance?,
  value_tolerance : @common.Tolerance?,
  absolute_step_tolerances : Array[Double]?,
  step_weights : Array[Double]?,
) -> Unit raise OptimizeError {
  @support.validate_tolerance(step_tolerance)
  @support.validate_tolerance(value_tolerance)
  if absolute_step_tolerances is Some(tolerances) &&
    (
      tolerances.length() != n ||
      tolerances.any(value => !value.is_finite() || value < 0.0) ||
      (step_tolerance is Some(tolerance) && tolerance.absolute > 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid simplex coordinate tolerances")
  }
  if step_weights is Some(weights) &&
    (
      weights.length() != n ||
      weights.any(value => !value.is_finite() || value < 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid simplex coordinate weights")
  }
}

///|
fn nlopt_simplex_weights(
  weights : Array[Double]?,
  axes : ArrayView[Int32],
) -> Array[Double]? {
  weights.map(values => {
    let result = values.copy()
    // NLopt 2.11.0 removes fixed axes without shrinking its weight array.
    for i, axis in axes {
      result[axis] = values[i]
    }
    result
  })
}

///|
/// NLopt-derived bounded Nelder-Mead simplex search with per-coordinate steps.
/// Infinite bounds and fixed coordinates are allowed. The target is reached
/// only for a value strictly less than `target_value`, as in NLopt's simplex.
/// Objective values must be finite and callback errors propagate.
///
/// `step_tolerance` uses NLopt's weighted L1 relative test and a common
/// absolute tolerance for each free coordinate. Alternatively,
/// `absolute_step_tolerances` supplies a tolerance per coordinate and requires
/// the common absolute tolerance to be zero. `step_weights` defaults to one;
/// with fixed coordinates it follows NLopt 2.11.0's dimension elimination,
/// which uses the first weights rather than removing those for fixed axes.
/// `value_tolerance` uses NLopt's relative and absolute function tests.
/// Time limits are not supported and `max_iterations` is specific to nlopt4m.
/// Tolerance stops do not certify optimality.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_nelder_mead(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [-1.0],
///     [1.0],
///     [0.1],
///     target_value=1.0e-8,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
#alias(nlopt_ln_neldermead)
pub fn nlopt_nelder_mead(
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
  let axes = nlopt_simplex_axes(initial, lower, upper, initial_step)
  nlopt_simplex_validate_tolerances(
    initial.length(),
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
    step_weights,
  )
  let run : NloptSimplexRun = {
    objective,
    lower: lower.to_owned(),
    upper: upper.to_owned(),
    axes,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances: absolute_step_tolerances.map(values => {
      values.copy()
    }),
    step_weights: nlopt_simplex_weights(step_weights, axes[:]),
    best: initial.to_owned(),
    best_value: 0.0,
    evaluations: 0,
    iterations: 0,
    termination: FixedDomain,
    value_spread: 0.0,
  }
  let step = initial_step.to_owned()
  run.run(step[:], max_iterations, None, 0.0) catch {
    NloptSimplexStop => ()
    error => raise error
  }
  {
    x: run.best,
    value: run.best_value,
    iterations: run.iterations,
    evaluations: run.evaluations,
    termination: run.termination,
  }
}
