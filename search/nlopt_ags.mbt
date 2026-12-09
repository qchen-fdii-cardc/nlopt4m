// Adapted from NLopt 2.11.0 src/algs/ags/solver.cc and ags.cc.
// Copyright (c) 2018 Sovrasov V.; the MIT notice is in ags_evolvent.mbt.

///|
/// Termination of the NLopt-derived AGS search.
#derive(Debug, Eq)
pub(all) enum NloptAgsTermination {
  Success
  FixedDomain
  EvaluationLimit
  NoFeasiblePoint
}

///|
/// Result of an NLopt-derived AGS search. `evaluations` is NLopt's reported
/// count; `objective_calls` also includes the all-fixed-domain special case.
/// If `feasibility_known` is false, `feasible` is unknown, not false.
#derive(Debug)
pub(all) struct NloptAgsSolution {
  x : Array[Double]
  value : Double?
  feasible : Bool
  feasibility_known : Bool
  trials : Int32
  evaluations : Int32
  objective_calls : Int32
  constraint_evaluations : Array[Int32]
  termination : NloptAgsTermination
}

///|
priv struct NloptAgsTrial {
  coordinate : Double
  x : Array[Double]
  values : Array[Double]
  index : Int32
}

///|
priv struct NloptAgsInterval {
  left : NloptAgsTrial
  mut right : NloptAgsTrial
  mut delta : Double
  mut characteristic : Double
}

///|
priv struct NloptAgsState {
  objective : (ArrayView[Double]) -> Double raise
  constraints : ArrayView[(ArrayView[Double]) -> Double raise]
  lower : Array[Double]
  upper : Array[Double]
  axes : Array[Int32]
  estimates : Array[Double]
  levels : Array[Double]
  constraint_evaluations : Array[Int32]
  mut objective_evaluations : Int32
  mut trials : Int32
  mut max_index : Int32
  mut refill : Bool
}

///|
fn NloptAgsState::evaluate(
  self : NloptAgsState,
  coordinate : Double,
) -> NloptAgsTrial raise {
  let image = ags_evolvent(coordinate, self.axes.length(), 12)
  let x = self.lower.copy()
  for i, axis in self.axes {
    let width = self.upper[axis] - self.lower[axis]
    x[axis] = width * (image[i] - 0.5) +
      0.5 * (self.lower[axis] + self.upper[axis])
    if !x[axis].is_finite() {
      raise OptimizeError::NumericalFailure("AGS domain transform overflow")
    }
  }
  let values = Array::make(self.constraints.length() + 1, 0.0)
  let mut index = 0
  self.trials += 1
  while index < self.constraints.length() {
    self.constraint_evaluations[index] += 1
    let value = self.constraints[index](x)
    if !value.is_finite() {
      raise OptimizeError::InvalidEvaluation("non-finite AGS constraint")
    }
    values[index] = -value
    if value < 0.0 {
      break
    }
    index += 1
  }
  if index > self.max_index {
    self.max_index = index
    for i in 0..<index {
      self.levels[i] = -0.001 * self.estimates[i]
    }
    self.refill = true
  }
  if index == self.constraints.length() {
    self.objective_evaluations += 1
    values[index] = value_only(self.objective, x)
  }
  if index == self.max_index && values[index] < self.levels[index] {
    self.levels[index] = values[index]
    self.refill = true
  }
  { coordinate, x, values, index, }
}

///|
fn nlopt_ags_delta(
  left : Double,
  right : Double,
  dimension : Int32,
) -> Double raise OptimizeError {
  let delta = @math.pow(right - left, 1.0 / dimension.to_double())
  if !delta.is_finite() || delta <= 0.0 {
    raise OptimizeError::NumericalFailure("invalid AGS interval")
  }
  delta
}

///|
fn NloptAgsState::update_h(
  self : NloptAgsState,
  value : Double,
  index : Int32,
) -> Unit raise OptimizeError {
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("AGS Holder estimate overflow")
  }
  if value > self.estimates[index] ||
    (self.estimates[index] == 1.0 && value > 1.0e-12) {
    self.estimates[index] = value
    self.refill = true
  }
}

///|
fn NloptAgsState::update_interval(
  self : NloptAgsState,
  intervals : Array[NloptAgsInterval],
  position : Int32,
) -> Unit raise {
  let interval = intervals[position]
  let left = interval.left
  let right = interval.right
  if left.index < 0 {
    return
  }
  if left.index == right.index {
    self.update_h(
      (right.values[left.index] - left.values[left.index]).abs() /
      interval.delta,
      left.index,
    )
  } else {
    let mut next = position + 1
    while next < intervals.length() && intervals[next].left.index < left.index {
      next += 1
    }
    if next < intervals.length() {
      let neighbor = intervals[next].left
      self.update_h(
        (neighbor.values[left.index] - left.values[left.index]).abs() /
        nlopt_ags_delta(
          left.coordinate,
          neighbor.coordinate,
          self.axes.length(),
        ),
        left.index,
      )
    }
    let mut previous = position - 1
    while previous > 0 && intervals[previous].left.index < left.index {
      previous -= 1
    }
    if previous > 0 && intervals[previous].left.index >= left.index {
      let neighbor = intervals[previous].left
      self.update_h(
        (neighbor.values[left.index] - left.values[left.index]).abs() /
        nlopt_ags_delta(
          neighbor.coordinate,
          left.coordinate,
          self.axes.length(),
        ),
        left.index,
      )
    }
  }
}

///|
fn NloptAgsState::characteristic(
  self : NloptAgsState,
  interval : NloptAgsInterval,
) -> Double raise OptimizeError {
  let left = interval.left
  let right = interval.right
  let index = left.index.max(right.index)
  let scale = 3.0 * self.estimates[index]
  let value = if left.index == right.index {
    let difference = (right.values[index] - left.values[index]) / scale
    interval.delta +
    difference * difference / interval.delta -
    2.0 *
    (right.values[index] + left.values[index] - 2.0 * self.levels[index]) /
    scale
  } else {
    let higher = if left.index > right.index { left } else { right }
    2.0 * interval.delta -
    4.0 * (higher.values[index] - self.levels[index]) / scale
  }
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("AGS characteristic overflow")
  }
  value
}

///|
fn nlopt_ags_heap_push(
  heap : Array[NloptAgsInterval],
  value : NloptAgsInterval,
) -> Unit {
  heap.push(value)
  let mut index = heap.length() - 1
  while index > 0 {
    let parent = (index - 1) / 2
    if !(heap[parent].characteristic < value.characteristic) {
      break
    }
    heap[index] = heap[parent]
    index = parent
  }
  heap[index] = value
}

///|
fn nlopt_ags_heap_pop(heap : Array[NloptAgsInterval]) -> NloptAgsInterval {
  let top = heap[0]
  guard heap.pop() is Some(last) else { abort("empty AGS queue") }
  if !heap.is_empty() {
    let mut index = 0
    while 2 * index + 1 < heap.length() {
      let left = 2 * index + 1
      let right = left + 1
      let child = if right < heap.length() &&
        !(heap[right].characteristic < heap[left].characteristic) {
        right
      } else {
        left
      }
      heap[index] = heap[child]
      index = child
    }
    while index > 0 {
      let parent = (index - 1) / 2
      if !(heap[parent].characteristic < last.characteristic) {
        break
      }
      heap[index] = heap[parent]
      index = parent
    }
    heap[index] = last
  }
  top
}

///|
fn NloptAgsState::refill_queue(
  self : NloptAgsState,
  intervals : Array[NloptAgsInterval],
  heap : Array[NloptAgsInterval],
) -> Unit raise {
  heap.clear()
  for interval in intervals {
    interval.characteristic = self.characteristic(interval)
    nlopt_ags_heap_push(heap, interval)
  }
  self.refill = false
}

///|
fn NloptAgsState::next_coordinate(
  self : NloptAgsState,
  interval : NloptAgsInterval,
) -> Double raise OptimizeError {
  let left = interval.left
  let right = interval.right
  let middle = 0.5 * (left.coordinate + right.coordinate)
  if left.index != right.index {
    return middle
  }
  let difference = right.values[left.index] - left.values[left.index]
  let shift = 0.5 *
    @math.pow(
      difference.abs() / self.estimates[left.index],
      self.axes.length().to_double(),
    ) /
    3.0
  let coordinate = middle - (if difference > 0.0 { shift } else { -shift })
  if !coordinate.is_finite() {
    raise OptimizeError::NumericalFailure("AGS coordinate overflow")
  }
  coordinate
}

///|
/// NLopt-derived `NLOPT_GN_AGS` with the pinned default parameters and no local
/// refinement. Constraints use `g(x)>=0`, are evaluated in order, and ignore
/// tolerance as in the pinned AGS backend. The initial point is used only when
/// no feasible point is selected. AGS treats `max_evaluations` as an iteration
/// limit, not a strict objective-call budget, and evaluates at least three
/// trials. Its final trial is evaluated but not eligible for the returned best.
///
/// Finite boxes with at most ten free coordinates and ten constraints are
/// supported. As in NLopt, an all-fixed box evaluates only the objective,
/// reports zero evaluations and does not check constraints; the result marks
/// their feasibility unknown. Time limits, cancellation and non-default
/// algorithm parameters are unsupported. Callback values must be finite.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_ags(
///     x => x[0] * x[0],
///     [],
///     [0.5],
///     [-1.0],
///     [1.0],
///     max_evaluations=20,
///   )
///   assert_true(result.feasible)
/// }
/// ```
pub fn nlopt_gn_ags(
  objective : (ArrayView[Double]) -> Double raise,
  constraints : ArrayView[(ArrayView[Double]) -> Double raise],
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> NloptAgsSolution raise {
  validate_search_limits(0, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  if axes.length() > 10 || constraints.length() > 10 {
    raise OptimizeError::InvalidInput(
      "unsupported AGS dimension or constraints",
    )
  }
  if axes.is_empty() {
    let value = value_only(objective, initial)
    return {
      x: initial.to_owned(),
      value: Some(value),
      feasible: constraints.is_empty(),
      feasibility_known: constraints.is_empty(),
      trials: 0,
      evaluations: 0,
      objective_calls: 1,
      constraint_evaluations: Array::make(constraints.length(), 0),
      termination: FixedDomain,
    }
  }
  let state : NloptAgsState = {
    objective,
    constraints,
    lower: lo,
    upper: hi,
    axes,
    estimates: Array::make(constraints.length() + 1, 1.0),
    levels: Array::make(constraints.length() + 1, 1.7976931348623157e308),
    constraint_evaluations: Array::make(constraints.length(), 0),
    objective_evaluations: 0,
    trials: 0,
    max_index: -1,
    refill: false,
  }
  let first = state.evaluate(0.5)
  let endpoint_left : NloptAgsTrial = {
    coordinate: 0.0,
    x: [],
    values: [],
    index: -1,
  }
  let endpoint_right : NloptAgsTrial = {
    coordinate: 1.0,
    x: [],
    values: [],
    index: -1,
  }
  let intervals : Array[NloptAgsInterval] = [
    {
      left: endpoint_left,
      right: first,
      delta: nlopt_ags_delta(0.0, 0.5, axes.length()),
      characteristic: 0.0,
    },
    {
      left: first,
      right: endpoint_right,
      delta: nlopt_ags_delta(0.5, 1.0, axes.length()),
      characteristic: 0.0,
    },
  ]
  state.update_interval(intervals, 0)
  state.update_interval(intervals, 1)
  let heap : Array[NloptAgsInterval] = []
  state.refill_queue(intervals, heap)
  let mut selected = nlopt_ags_heap_pop(heap)
  let mut coordinate = state.next_coordinate(selected)
  let mut need_stop = (
      first.index == constraints.length() &&
      target_value is Some(target) &&
      first.values[first.index] < target
    ) ||
    coordinate <= selected.left.coordinate ||
    coordinate >= selected.right.coordinate
  let mut trial = state.evaluate(coordinate)
  let mut best = first
  let mut iterations = 2
  for ;; {
    let mut position = 0
    while position < intervals.length() &&
          intervals[position].left.coordinate != selected.left.coordinate {
      position += 1
    }
    if position == intervals.length() {
      raise OptimizeError::NumericalFailure("missing AGS interval")
    }
    let new_interval : NloptAgsInterval = {
      left: trial,
      right: selected.right,
      delta: nlopt_ags_delta(
        trial.coordinate,
        selected.right.coordinate,
        axes.length(),
      ),
      characteristic: 0.0,
    }
    selected.right = trial
    selected.delta = nlopt_ags_delta(
      selected.left.coordinate,
      trial.coordinate,
      axes.length(),
    )
    intervals.insert(position + 1, new_interval)
    state.update_interval(intervals, position + 1)
    state.update_interval(intervals, position)
    if !state.refill {
      new_interval.characteristic = state.characteristic(new_interval)
      selected.characteristic = state.characteristic(selected)
      nlopt_ags_heap_push(heap, new_interval)
      nlopt_ags_heap_push(heap, selected)
    }
    if trial.index > best.index ||
      (
        trial.index == best.index &&
        trial.values[trial.index] < best.values[best.index]
      ) {
      best = trial
      state.refill = true
      if trial.index == constraints.length() &&
        target_value is Some(target) &&
        trial.values[trial.index] < target {
        need_stop = true
      }
    }
    if state.refill || heap.is_empty() {
      state.refill_queue(intervals, heap)
    }
    selected = nlopt_ags_heap_pop(heap)
    coordinate = state.next_coordinate(selected)
    if coordinate <= selected.left.coordinate ||
      coordinate >= selected.right.coordinate {
      need_stop = true
    }
    trial = state.evaluate(coordinate)
    iterations += 1
    if iterations >= max_evaluations || need_stop {
      break
    }
  }
  let feasible = best.index == constraints.length()
  let termination : NloptAgsTermination = if !feasible {
    NoFeasiblePoint
  } else if (if constraints.is_empty() {
      state.objective_evaluations
    } else {
      state.constraint_evaluations[0]
    }) >=
    max_evaluations {
    EvaluationLimit
  } else {
    Success
  }
  {
    x: if feasible {
      best.x.copy()
    } else {
      initial.to_owned()
    },
    value: if feasible {
      Some(best.values[best.index])
    } else {
      None
    },
    feasible,
    feasibility_known: feasible,
    trials: state.trials,
    evaluations: state.objective_evaluations,
    objective_calls: state.objective_evaluations,
    constraint_evaluations: state.constraint_evaluations,
    termination,
  }
}
