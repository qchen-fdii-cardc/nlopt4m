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
priv suberror NloptSimplexStop {
  NloptSimplexStop
}

///|
priv struct NloptSimplexRun {
  objective : (ArrayView[Double]) -> Double raise
  lower : Array[Double]
  upper : Array[Double]
  axes : Array[Int32]
  max_evaluations : Int32
  target_value : Double?
  mut best : Array[Double]
  mut best_value : Double
  mut evaluations : Int32
  mut iterations : Int32
  mut termination : SearchTermination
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
    self.termination = TargetReached
    raise NloptSimplexStop
  }
  if self.evaluations >= self.max_evaluations {
    self.termination = MaxEvaluations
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
) -> Unit raise {
  let start = self.best.copy()
  let first = self.evaluate(start)
  let vertices : Array[SimplexVertex] = [{ x: start, value: first, }]
  if self.axes.is_empty() {
    self.termination = Stagnated
    return
  }
  if max_iterations == 0 {
    self.termination = MaxIterations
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
      raise OptimizeError::InvalidInput("simplex initial step is too small")
    }
    let value = self.evaluate(point)
    vertices.push({ x: point, value, })
  }
  let n = self.axes.length()
  for ;; {
    if self.iterations >= max_iterations {
      self.termination = MaxIterations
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
    guard self.reflect(center[:], worst.x[:], 1.0) is Some(reflected) else {
      self.termination = Stagnated
      return
    }
    let reflected_value = self.evaluate(reflected)
    if reflected_value < best.value {
      guard self.reflect(center[:], worst.x[:], 2.0) is Some(expanded) else {
        self.termination = Stagnated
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
        self.termination = Stagnated
        return
      }
      let contracted_value = self.evaluate(contracted)
      if contracted_value < reflected_value && contracted_value < worst.value {
        vertices[high_index] = { x: contracted, value: contracted_value, }
      } else {
        for i in 0..<=n {
          if i != order[0] {
            guard self.reflect(best.x[:], vertices[i].x[:], -0.5) is Some(point) else {
              self.termination = Stagnated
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
/// NLopt-derived bounded Nelder-Mead simplex search with per-coordinate steps.
/// Infinite bounds and fixed coordinates are allowed. The target is reached
/// only for a value strictly less than `target_value`, as in NLopt's simplex.
/// Objective values must be finite and callback errors propagate.
///
/// This implements NLopt's simplex operations, but not its time, function or
/// coordinate tolerance controls; `max_iterations` is specific to nlopt4m.
/// `Stagnated` reports coincident trial points, not a convergence certificate.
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
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn nlopt_nelder_mead(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  initial_step : ArrayView[Double],
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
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
  let run : NloptSimplexRun = {
    objective,
    lower: lower.to_owned(),
    upper: upper.to_owned(),
    axes,
    max_evaluations,
    target_value,
    best: initial.to_owned(),
    best_value: 0.0,
    evaluations: 0,
    iterations: 0,
    termination: Stagnated,
  }
  let step = initial_step.to_owned()
  run.run(step[:], max_iterations) catch {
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
