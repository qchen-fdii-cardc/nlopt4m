// Adapted from NLopt 2.11.0 src/algs/direct/DIRect.c and DIRsubrout.c.
// Copyright (c) 1999, 2000, 2001 North Carolina State University.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum Stop {
  EvaluationLimit
  IterationLimit
  StopValue
  ParameterTolerance
}

///|
#derive(Debug)
pub(all) struct Solution {
  x : Array[Double]
  value : Double
  feasible : Bool
  evaluations : Int32
  iterations : Int32
  stop : Stop
}

///|
fn insert_after(
  group : Array[Int32],
  id : Int32,
  points : Array[InitialPoint],
  start : Int32,
) -> Unit {
  let value = points[id].value
  let mut position = start + 1
  while position < group.length() && !(value < points[group[position]].value) {
    position += 1
  }
  group.insert(position, id)
}

///|
fn insert_pair(
  group : Array[Int32],
  first : Int32,
  second : Int32,
  points : Array[InitialPoint],
) -> Unit {
  if group.is_empty() {
    if points[second].value < points[first].value {
      group.push(second)
      group.push(first)
    } else {
      group.push(first)
      group.push(second)
    }
    return
  }
  let head = group[0]
  let f1 = points[first].value
  let f2 = points[second].value
  let old = points[head].value
  if f2 < f1 {
    if f2 < old {
      group.insert(0, second)
      if f1 < old {
        group.insert(1, first)
      } else {
        insert_after(group, first, points, 1)
      }
    } else {
      insert_after(group, second, points, 0)
      insert_after(group, first, points, 0)
    }
  } else if f1 < old {
    group.insert(0, first)
    if old < f2 {
      insert_after(group, second, points, 1)
    } else {
      group.insert(1, second)
    }
  } else {
    insert_after(group, first, points, 0)
    insert_after(group, second, points, 0)
  }
}

///|
fn level_group(groups : Array[Array[Int32]], level : Int32) -> Array[Int32] {
  while groups.length() <= level {
    groups.push([])
  }
  groups[level]
}

///|
fn insert_rectangles(
  groups : Array[Array[Int32]],
  points : Array[InitialPoint],
  parent : Int32,
  first_sample : Int32,
  count : Int32,
  locally_biased : Bool,
) -> Unit raise @common.OptimizeError {
  for i in 0..<(count / 2) {
    let first = first_sample + 2 * i
    let second = first + 1
    let (level, _) = rectangle_level(
      points[first].rectangle.depth,
      locally_biased~,
    )
    let group = level_group(groups, level)
    insert_pair(group, first, second, points)
  }
  let (level, _) = rectangle_level(
    points[parent].rectangle.depth,
    locally_biased~,
  )
  let group = level_group(groups, level)
  if group.is_empty() {
    group.push(parent)
  } else if points[parent].value < points[group[0]].value {
    group.insert(0, parent)
  } else {
    insert_after(group, parent, points, 0)
  }
}

///|
fn level_size(
  level : Int32,
  dimension : Int32,
  locally_biased : Bool,
) -> Double raise @common.OptimizeError {
  let exponent = if locally_biased { level } else { level / dimension }
  let mut divisor = 1.0
  for _ in 0..<exponent {
    divisor *= 3.0
  }
  let numerator = if locally_biased {
    1.0
  } else {
    let remaining = (level % dimension).to_double()
    (dimension.to_double() - remaining + remaining / 9.0).sqrt() * 0.5
  }
  let size = numerator / divisor
  if !size.is_finite() || size <= 0.0 {
    raise @common.OptimizeError::NumericalFailure(
      "original DIRECT level underflow",
    )
  }
  size
}

///|
/// Run the original DIRECT core for a finite nondegenerate unconstrained box.
pub fn minimize(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  locally_biased~ : Bool,
  max_evaluations~ : Int32,
  max_iterations~ : Int32,
  target_value? : Double,
  relative_step_tolerance~ : Double = 0.0,
  sigma_relative_tolerance~ : Double = 0.0,
) -> Solution raise {
  minimize_with_feasibility(
    x => (objective(x), true),
    lower,
    upper,
    locally_biased~,
    max_evaluations~,
    max_iterations~,
    target_value?,
    relative_step_tolerance~,
    sigma_relative_tolerance~,
  )
}

///|
/// Run original DIRECT with feasible and undefined objective evaluations.
pub fn minimize_with_feasibility(
  objective : (ArrayView[Double]) -> (Double, Bool) raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  locally_biased~ : Bool,
  max_evaluations~ : Int32,
  max_iterations~ : Int32,
  target_value? : Double,
  relative_step_tolerance~ : Double = 0.0,
  sigma_relative_tolerance~ : Double = 0.0,
) -> Solution raise {
  if max_evaluations <= 0 ||
    max_iterations < 0 ||
    (target_value is Some(target) && !target.is_finite()) ||
    !relative_step_tolerance.is_finite() ||
    relative_step_tolerance < 0.0 ||
    !sigma_relative_tolerance.is_finite() ||
    sigma_relative_tolerance < 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid original DIRECT limit")
  }
  let state = initialize(lower, upper, objective)
  let points = state.points
  let groups : Array[Array[Int32]] = []
  insert_rectangles(groups, points, 0, 1, points.length() - 1, locally_biased)
  let n = lower.length()
  let widths = [ for i in 0..<n => upper[i] - lower[i] ]
  let offsets = [ for i in 0..<n => lower[i] / widths[i] ]
  let mut best = state.best
  let mut best_value = state.best_value
  let mut maximum_value = state.maximum_value
  let mut has_feasible = state.has_feasible
  let mut has_infeasible = state.has_infeasible
  let mut increased_budget = false
  let mut budget = max_evaluations.to_int64()
  let mut iterations = 0
  let mut stop : Stop = IterationLimit
  for _ in 0..<max_iterations {
    let candidates : Array[Candidate] = []
    let candidate_groups : Array[Array[Candidate]] = []
    for level, group in groups {
      if !group.is_empty() {
        let size = level_size(level, n, locally_biased)
        let entries = [
          for id in group => {
            { id, level, size, value: points[id].value, flag: points[id].flag, }
          }
        ]
        candidates.push(entries[0])
        candidate_groups.push(entries)
      }
    }
    let selected = choose(
      candidates,
      best_value,
      0.0,
      0.0,
      no_feasible=!has_feasible,
    )
    let selected = if locally_biased {
      selected
    } else {
      append_ties(selected, candidate_groups, 5000)
    }
    if selected.is_empty() {
      raise @common.OptimizeError::NumericalFailure(
        "original DIRECT selected no rectangles",
      )
    }
    for candidate in selected {
      let group = groups[candidate.level]
      let mut index = 0
      while index < group.length() && group[index] != candidate.id {
        index += 1
      }
      if index == group.length() {
        raise @common.OptimizeError::NumericalFailure(
          "missing original DIRECT rectangle",
        )
      }
      ignore(group.remove(index))
      let parent = points[candidate.id].rectangle
      let (_, axes) = rectangle_level(parent.depth, locally_biased=true)
      let mut divisor = 1.0
      for _ in 0..<(parent.depth[axes[0]] + 1) {
        divisor *= 3.0
      }
      let delta = 1.0 / divisor
      let samples = sample_rectangles(parent, delta)
      let sample_values : Array[Double] = []
      for sample in samples {
        let x = [
          for i in 0..<n => (sample.center[i] + offsets[i]) * widths[i]
        ]
        if x.any(v => !v.is_finite()) {
          raise @common.OptimizeError::NumericalFailure(
            "original DIRECT coordinate overflow",
          )
        }
        let (value, feasible) = objective(x)
        if feasible && !value.is_finite() {
          raise @common.OptimizeError::InvalidEvaluation(
            "non-finite original DIRECT value",
          )
        }
        let stored = if feasible { value } else { maximum_value }
        sample_values.push(stored)
        points.push({
          rectangle: sample,
          value: stored,
          flag: if feasible {
            0
          } else {
            2
          },
        })
        if feasible {
          has_feasible = true
          maximum_value = maximum_value.max(value)
          if value < best_value {
            best = points.length() - 1
            best_value = value
          }
        } else {
          has_infeasible = true
        }
      }
      divide_rectangles(parent, samples, sample_values)
      insert_rectangles(
        groups,
        points,
        candidate.id,
        points.length() - samples.length(),
        samples.length(),
        locally_biased,
      )
    }
    iterations += 1
    let best_rectangle = points[best].rectangle
    if relative_step_tolerance > 0.0 {
      let (level, _) = rectangle_level(
        best_rectangle.depth,
        locally_biased=false,
      )
      let mut divisor = 1.0
      for _ in 0..<level {
        divisor *= 3.0
      }
      let volume_percent = 1.0 / divisor * 100.0
      let limit_percent = @math.pow(relative_step_tolerance, n.to_double()) *
        100.0
      if limit_percent > 0.0 && volume_percent <= limit_percent {
        stop = ParameterTolerance
        break
      }
    }
    if sigma_relative_tolerance > 0.0 {
      let (level, _) = rectangle_level(best_rectangle.depth, locally_biased~)
      if level_size(level, n, locally_biased) <=
        sigma_relative_tolerance * 100.0 {
        stop = ParameterTolerance
        break
      }
    }
    if target_value is Some(target) {
      let divisor = if target == 0.0 { 1.0 } else { target.abs() }
      if (best_value - target) * 100.0 / divisor <= 0.0 {
        stop = StopValue
        break
      }
    }
    if has_infeasible {
      replace_infeasible(points, groups, locally_biased~)
    }
    if increased_budget {
      budget = points.length().to_int64() + max_evaluations.to_int64()
      if has_feasible {
        increased_budget = false
      }
    }
    if points.length().to_int64() > budget {
      if has_feasible {
        stop = EvaluationLimit
        break
      }
      increased_budget = true
      budget = points.length().to_int64() + max_evaluations.to_int64()
    }
  }
  let center = points[best].rectangle.center
  {
    x: [
      for i in 0..<n => center[i] * widths[i] + widths[i] * offsets[i]
    ],
    value: best_value,
    feasible: has_feasible,
    evaluations: points.length(),
    iterations,
    stop,
  }
}
