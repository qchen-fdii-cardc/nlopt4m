// Adapted from NLopt 2.11.0 src/algs/direct/DIRsubrout.c.
// Copyright (c) 1999, 2000, 2001 North Carolina State University.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug)
pub(all) struct Rectangle {
  center : Array[Double]
  depth : Array[Int32]
}

///|
/// Return the upstream level and the longest-side axes, in coordinate order.
pub fn rectangle_level(
  depth : ArrayView[Int32],
  locally_biased~ : Bool,
) -> (Int32, Array[Int32]) raise @common.OptimizeError {
  if depth.is_empty() || depth.any(d => d < 0) {
    raise @common.OptimizeError::InvalidInput("invalid original DIRECT depths")
  }
  let minimum = depth.fold(init=depth[0], (a, b) => a.min(b))
  let axes = [ for i in 0..<depth.length() if depth[i] == minimum => i ]
  if locally_biased {
    return (minimum, axes)
  }
  let first = depth[0]
  let same_first = depth.fold(init=0, (count, d) => {
    if d == first {
      count + 1
    } else {
      count
    }
  })
  let n = depth.length()
  let level = minimum.to_int64() * n.to_int64() +
    (if minimum == first { n - same_first } else { same_first }).to_int64()
  if level > 2147483647L {
    raise @common.OptimizeError::NumericalFailure(
      "original DIRECT level overflow",
    )
  }
  (level.to_int(), axes)
}

///|
/// Generate plus/minus samples for the longest sides in upstream order.
pub fn sample_rectangles(
  rectangle : Rectangle,
  delta : Double,
) -> Array[Rectangle] raise @common.OptimizeError {
  let n = rectangle.depth.length()
  if rectangle.center.length() != n ||
    rectangle.center.any(x => !x.is_finite()) ||
    !delta.is_finite() ||
    delta <= 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid original DIRECT rectangle",
    )
  }
  let (_, axes) = rectangle_level(rectangle.depth, locally_biased=true)
  let samples : Array[Rectangle] = []
  for axis in axes {
    let plus = rectangle.center.copy()
    let minus = rectangle.center.copy()
    plus[axis] += delta
    minus[axis] -= delta
    if !plus[axis].is_finite() || !minus[axis].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "original DIRECT sample overflow",
      )
    }
    samples.push({ center: plus, depth: rectangle.depth.copy(), })
    samples.push({ center: minus, depth: rectangle.depth.copy(), })
  }
  samples
}

///|
/// Apply DIRECT's stable ascending pair-minimum division to the sampled sides.
pub fn divide_rectangles(
  rectangle : Rectangle,
  samples : Array[Rectangle],
  values : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  let (_, axes) = rectangle_level(rectangle.depth, locally_biased=true)
  if rectangle.center.length() != rectangle.depth.length() ||
    samples.length() != axes.length() * 2 ||
    values.length() != samples.length() ||
    values.any(value => value.is_nan() || value == -(1.0 / 0.0)) ||
    samples.any(sample => sample.depth != rectangle.depth) ||
    samples.any(sample => sample.center.length() != rectangle.depth.length()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid original DIRECT division",
    )
  }
  if rectangle.depth[axes[0]] == 2147483647 {
    raise @common.OptimizeError::NumericalFailure(
      "original DIRECT depth overflow",
    )
  }
  let order : Array[Int32] = []
  for pair in 0..<axes.length() {
    let score = values[2 * pair].min(values[2 * pair + 1])
    let mut position = 0
    while position < order.length() &&
          values[2 * order[position]].min(values[2 * order[position] + 1]) <=
          score {
      position += 1
    }
    order.insert(position, pair)
  }
  let next_depth = rectangle.depth[axes[0]] + 1
  for i in 0..<order.length() {
    let axis = axes[order[i]]
    rectangle.depth[axis] = next_depth
    for j in i..<order.length() {
      let pair = order[j]
      samples[2 * pair].depth[axis] = next_depth
      samples[2 * pair + 1].depth[axis] = next_depth
    }
  }
}
