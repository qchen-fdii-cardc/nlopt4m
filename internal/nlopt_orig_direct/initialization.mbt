// Adapted from NLopt 2.11.0 src/algs/direct/DIRsubrout.c and DIRserial.c.
// Copyright (c) 1999, 2000, 2001 North Carolina State University.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug)
pub(all) struct InitialPoint {
  rectangle : Rectangle
  value : Double
  flag : Int32
}

///|
#derive(Debug)
pub(all) struct InitialState {
  points : Array[InitialPoint]
  best : Int32
  best_value : Double
  maximum_value : Double
  has_feasible : Bool
  has_infeasible : Bool
}

///|
/// Build the initial original-DIRECT rectangles. The callback returns a value
/// and whether the point is feasible; infeasible values are not used directly.
pub fn initialize(
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  objective : (ArrayView[Double]) -> (Double, Bool) raise,
) -> InitialState raise {
  let n = lower.length()
  if n == 0 || upper.length() != n {
    raise @common.OptimizeError::InvalidInput("invalid original DIRECT domain")
  }
  let widths = Array::make(n, 0.0)
  let offsets = Array::make(n, 0.0)
  for i in 0..<n {
    if !lower[i].is_finite() || !upper[i].is_finite() || lower[i] >= upper[i] {
      raise @common.OptimizeError::InvalidInput(
        "invalid original DIRECT bounds",
      )
    }
    widths[i] = upper[i] - lower[i]
    offsets[i] = lower[i] / widths[i]
    if !widths[i].is_finite() || !offsets[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "original DIRECT domain overflow",
      )
    }
  }
  let parent : Rectangle = {
    center: Array::make(n, 0.5),
    depth: Array::make(n, 0),
  }
  let samples = sample_rectangles(parent, 1.0 / 3.0)
  let rectangles = [parent]
  for sample in samples {
    rectangles.push(sample)
  }
  let values : Array[Double] = []
  let flags : Array[Int32] = []
  let mut best = 0
  let mut best_value = 1.0 / 0.0
  let mut maximum_value = 1.0 / 0.0
  let mut has_feasible = false
  let mut has_infeasible = false
  for i, rectangle in rectangles {
    let point = [
      for j in 0..<n => (rectangle.center[j] + offsets[j]) * widths[j]
    ]
    if point.any(v => !v.is_finite()) {
      raise @common.OptimizeError::NumericalFailure(
        "original DIRECT coordinate overflow",
      )
    }
    let (value, feasible) = objective(point)
    if feasible && !value.is_finite() {
      raise @common.OptimizeError::InvalidEvaluation(
        "non-finite original DIRECT value",
      )
    }
    if i == 0 {
      maximum_value = if feasible { value } else { 1.0 / 0.0 }
    } else if feasible {
      maximum_value = value.max(maximum_value)
    }
    let stored = if feasible { value } else { maximum_value }
    values.push(stored)
    flags.push(if feasible { 0 } else if i == 0 { 1 } else { 2 })
    if feasible {
      has_feasible = true
      if value < best_value {
        best_value = value
        best = i
      }
    } else {
      has_infeasible = true
    }
  }
  divide_rectangles(parent, samples, values[1:])
  let points = [
    for i in 0..<rectangles.length() => {
      { rectangle: rectangles[i], value: values[i], flag: flags[i], }
    }
  ]
  { points, best, best_value, maximum_value, has_feasible, has_infeasible, }
}
