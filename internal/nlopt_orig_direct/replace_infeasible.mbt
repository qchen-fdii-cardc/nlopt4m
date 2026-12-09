// Adapted from NLopt 2.11.0 src/algs/direct/DIRsubrout.c.
// Copyright (c) 1999, 2000, 2001 North Carolina State University.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
/// Apply the original DIRECT infeasible-point replacement and list resorting.
pub fn replace_infeasible(
  points : Array[InitialPoint],
  groups : Array[Array[Int32]],
  locally_biased~ : Bool,
) -> Unit raise @common.OptimizeError {
  if points.is_empty() {
    raise @common.OptimizeError::InvalidInput("original DIRECT has no points")
  }
  let n = points[0].rectangle.center.length()
  if n == 0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid original DIRECT dimension",
    )
  }
  if (points.length() - 1) / n + n > points.length() {
    raise @common.OptimizeError::InvalidInput(
      "incomplete original DIRECT points",
    )
  }
  for point in points {
    if point.rectangle.center.length() != n ||
      point.rectangle.depth.length() != n ||
      point.rectangle.depth.any(depth => depth < 0) {
      raise @common.OptimizeError::InvalidInput("invalid original DIRECT point")
    }
  }
  for id in 0..<points.length() {
    if points[id].flag <= 0 {
      continue
    }
    let rectangle = points[id].rectangle
    let bounds = [
      for axis in 0..<n => {
        // The upstream f2c indexing reads length as a transposed matrix.
        let depth = points[id / n + axis].rectangle.depth[id % n]
        let mut divisor = 1.0
        for _ in 0..<depth {
          divisor *= 3.0
        }
        1.0 / divisor
      }
    ]
    let mut best = 1.0 / 0.0
    let mut found = false
    for candidate in points {
      if candidate.flag != 0 {
        continue
      }
      let mut near = true
      for axis in 0..<n {
        let coordinate = candidate.rectangle.center[axis]
        if coordinate < rectangle.center[axis] - bounds[axis] ||
          coordinate > rectangle.center[axis] + bounds[axis] {
          near = false
          break
        }
      }
      if near {
        found = true
        best = best.min(candidate.value)
      }
    }
    if !found {
      points[id] = { ..points[id], value: 1.0 / 0.0, flag: 2, }
      continue
    }
    let value = best + best.abs() * 0.0000009999999974752427
    points[id] = { ..points[id], value, flag: 1, }
    let (level, _) = rectangle_level(rectangle.depth, locally_biased~)
    if level >= groups.length() {
      raise @common.OptimizeError::NumericalFailure(
        "missing original DIRECT level",
      )
    }
    let group = groups[level]
    let mut position = 0
    while position < group.length() && group[position] != id {
      position += 1
    }
    if position == group.length() {
      raise @common.OptimizeError::NumericalFailure(
        "missing original DIRECT rectangle",
      )
    }
    if position > 0 {
      ignore(group.remove(position))
      if value < points[group[0]].value {
        group.insert(0, id)
      } else {
        insert_after(group, id, points, 0)
      }
    }
  }
}
