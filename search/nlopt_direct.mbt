// Adapted from NLopt 2.11.0 src/algs/cdirect/cdirect.c.
// Copyright (c) 2007-2014 Massachusetts Institute of Technology
// The MIT license notice is reproduced in nlopt_nelder_mead.mbt.

///|
/// Why an NLopt-derived DIRECT search stopped.
#derive(Debug, Eq)
pub(all) enum NloptDirectTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
}

///|
/// Best point evaluated by an NLopt-derived DIRECT search.
#derive(Debug)
pub(all) struct NloptDirectSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  termination : NloptDirectTermination
}

///|
priv struct NloptDirectRectangle {
  center : Array[Double]
  width : Array[Double]
  value : Double
  mut diameter : Double
  mut age : Int32
}

///|
priv struct NloptDirectRun {
  objective : (ArrayView[Double]) -> Double raise
  lower : Array[Double]
  widths : Array[Double]
  axes : Array[Int32]
  rectangles : Array[NloptDirectRectangle]
  locally_biased : Bool
  scaled : Bool
  random : @rng.NloptMt19937?
  max_evaluations : Int32
  target_value : Double?
  step_tolerance : @common.Tolerance?
  absolute_step_tolerances : Array[Double]?
  mut best : Array[Double]
  mut best_value : Double
  mut evaluations : Int32
  mut age : Int32
  mut termination : NloptDirectTermination
}

///|
priv suberror NloptDirectStop {
  NloptDirectStop
}

///|
fn nlopt_direct_diameter(
  width : ArrayView[Double],
  locally_biased : Bool,
) -> Double {
  if locally_biased {
    let longest = width.fold(init=0.0, (a, b) => a.max(b))
    return Float::from_double(longest * 0.5).to_double()
  }
  let mut squares = 0.0
  for w in width {
    squares += w * w
  }
  Float::from_double(squares.sqrt() * 0.5).to_double()
}

///|
fn NloptDirectRun::evaluate(
  self : NloptDirectRun,
  center : ArrayView[Double],
  check_stop : Bool,
) -> Double raise {
  let point = self.lower.copy()
  for i, axis in self.axes {
    point[axis] = if self.scaled {
      self.lower[axis] + center[i] * self.widths[axis]
    } else {
      center[i]
    }
  }
  let value = value_only(self.objective, point[:])
  if self.evaluations == 0 || value < self.best_value {
    self.best = point
    self.best_value = value
  }
  self.evaluations += 1
  if check_stop {
    if self.target_value is Some(target) && self.best_value < target {
      self.termination = StopValue
      raise NloptDirectStop
    }
    if self.evaluations >= self.max_evaluations {
      self.termination = EvaluationLimit
      raise NloptDirectStop
    }
  }
  value
}

///|
fn NloptDirectRun::small(
  self : NloptDirectRun,
  width : ArrayView[Double],
) -> Bool {
  let relative = match self.step_tolerance {
    Some(tolerance) => tolerance.relative
    None => 0.0
  }
  let common_absolute = match self.step_tolerance {
    Some(tolerance) => tolerance.absolute
    None => 0.0
  }
  for i, axis in self.axes {
    let absolute = match self.absolute_step_tolerances {
      Some(tolerances) => tolerances[axis]
      None => common_absolute
    }
    let absolute = if self.scaled {
      absolute / self.widths[axis]
    } else {
      absolute
    }
    let relative_width = if self.scaled {
      relative
    } else {
      self.widths[axis] * relative
    }
    if width[i] > absolute && width[i] > relative_width {
      return false
    }
  }
  true
}

///|
fn NloptDirectRun::divide(
  self : NloptDirectRun,
  rectangle : NloptDirectRectangle,
) -> Unit raise {
  let n = self.axes.length()
  let mut longest = rectangle.width[0]
  let mut longest_axis = 0
  for i in 1..<n {
    if rectangle.width[i] > longest {
      longest = rectangle.width[i]
      longest_axis = i
    }
  }
  let mut equal_sides = 0
  for width in rectangle.width {
    if longest - width <= longest * 0.05 {
      equal_sides += 1
    }
  }
  if self.random is None && (self.locally_biased || equal_sides == n) {
    let values = Array::make(2 * n, 0.0)
    let order : Array[Int32] = []
    for i in 0..<n {
      if longest - rectangle.width[i] > longest * 0.05 {
        continue
      }
      order.push(i)
      let point = rectangle.center.copy()
      point[i] -= rectangle.width[i] * (1.0 / 3.0)
      values[2 * i] = self.evaluate(point[:], true)
      point[i] = rectangle.center[i] + rectangle.width[i] * (1.0 / 3.0)
      values[2 * i + 1] = self.evaluate(point[:], true)
    }
    order.sort_by((a, b) => {
      let comparison = values[2 * a]
        .min(values[2 * a + 1])
        .compare(values[2 * b].min(values[2 * b + 1]))
      if comparison == 0 {
        a.compare(b)
      } else {
        comparison
      }
    })
    for axis in order {
      rectangle.width[axis] *= 1.0 / 3.0
      rectangle.diameter = nlopt_direct_diameter(
        rectangle.width[:],
        self.locally_biased,
      )
      rectangle.age = self.age
      self.age += 1
      for side in 0..<2 {
        let center = rectangle.center.copy()
        center[axis] += rectangle.width[axis] * (2 * side - 1).to_double()
        self.rectangles.push({
          center,
          width: rectangle.width.copy(),
          value: values[2 * axis + side],
          diameter: rectangle.diameter,
          age: self.age,
        })
        self.age += 1
      }
    }
  } else {
    if self.random is Some(generator) && equal_sides > 1 {
      let mut chosen = generator.int(limit=equal_sides)
      for i in 0..<n {
        if longest - rectangle.width[i] <= longest * 0.05 {
          if chosen == 0 {
            longest_axis = i
            break
          }
          chosen -= 1
        }
      }
    }
    rectangle.width[longest_axis] *= 1.0 / 3.0
    rectangle.diameter = nlopt_direct_diameter(
      rectangle.width[:],
      self.locally_biased,
    )
    rectangle.age = self.age
    self.age += 1
    for side in 0..<2 {
      let center = rectangle.center.copy()
      center[longest_axis] += rectangle.width[longest_axis] *
        (2 * side - 1).to_double()
      let value = self.evaluate(center[:], true)
      self.rectangles.push({
        center,
        width: rectangle.width.copy(),
        value,
        diameter: rectangle.diameter,
        age: self.age,
      })
      self.age += 1
    }
  }
}

///|
fn nlopt_direct_hull(
  rectangles : ArrayView[NloptDirectRectangle],
  locally_biased : Bool,
) -> Array[NloptDirectRectangle] {
  let sorted = rectangles.to_owned()
  sorted.sort_by((a, b) => {
    let diameter = a.diameter.compare(b.diameter)
    if diameter != 0 {
      diameter
    } else {
      let value = a.value.compare(b.value)
      if value != 0 {
        value
      } else {
        a.age.compare(b.age)
      }
    }
  })
  let hull : Array[NloptDirectRectangle] = []
  let smallest = sorted[0]
  let largest_diameter = sorted[sorted.length() - 1].diameter
  let mut start = 0
  while start < sorted.length() &&
        sorted[start].diameter == smallest.diameter &&
        sorted[start].value == smallest.value &&
        (!locally_biased || start == 0) {
    hull.push(sorted[start])
    start += 1
  }
  if smallest.diameter == largest_diameter {
    return hull
  }
  let mut last = sorted.length() - 1
  while last > 0 && sorted[last - 1].diameter == largest_diameter {
    last -= 1
  }
  let largest = sorted[last]
  let slope = (largest.value - smallest.value) /
    (largest.diameter - smallest.diameter)
  while start < last && sorted[start].diameter == smallest.diameter {
    start += 1
  }
  for i in start..<last {
    let point = sorted[i]
    if point.value >
      smallest.value + (point.diameter - smallest.diameter) * slope {
      continue
    }
    if !hull.is_empty() && point.diameter == hull[hull.length() - 1].diameter {
      if !locally_biased && point.value == hull[hull.length() - 1].value {
        hull.push(point)
      }
      continue
    }
    while hull.length() > 1 {
      let t1 = hull[hull.length() - 1]
      let mut index = hull.length() - 2
      let mut t2 = hull[index]
      index -= 1
      while index >= 0 && t2.diameter == t1.diameter && t2.value == t1.value {
        t2 = hull[index]
        index -= 1
      }
      if index < 0 ||
        (t1.diameter - t2.diameter) * (point.value - t2.value) -
        (t1.value - t2.value) * (point.diameter - t2.diameter) >=
        0.0 {
        break
      }
      ignore(hull.pop())
    }
    hull.push(point)
  }
  if locally_biased {
    hull.push(largest)
  } else {
    while last < sorted.length() &&
          sorted[last].diameter == largest.diameter &&
          sorted[last].value == largest.value {
      hull.push(sorted[last])
      last += 1
    }
  }
  hull
}

///|
/// NLopt-derived scaled `NLOPT_GN_DIRECT` search. The original `direct`
/// remains independent. This port uses NLopt's rectangle sizes, hull selection
/// and subdivision rules; function, coordinate and time tolerances are not yet
/// supported, and its array-based hull can be slower than NLopt's tree.
/// Equal-value sort ties use coordinate order. The target comparison is strict.
/// Like NLopt 2.11.0, the initial center is not checked against the target or
/// evaluation limit until the next trial; a limit of one can make two calls.
/// `max_iterations` is an additional nlopt4m subdivision-round limit.
/// A fully fixed box is evaluated once and reports `FixedDomain`.
/// `step_tolerance` compares rectangle widths to absolute tolerances and to
/// relative tolerances times the initial box widths. `absolute_step_tolerances`
/// supplies per-coordinate absolute tolerances and cannot be combined with a
/// nonzero `step_tolerance.absolute`. `value_tolerance` compares successive
/// best values after a subdivision round. Parameter tolerance takes priority
/// over function tolerance. Time limits and cancellation are not supported.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_direct(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
pub fn nlopt_gn_direct(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  magic_epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
) -> NloptDirectSolution raise {
  nlopt_direct_impl(
    objective,
    lower,
    upper,
    false,
    true,
    None,
    magic_epsilon,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
  )
}

///|
/// NLopt-derived scaled `NLOPT_GN_DIRECT_L`, with local-bias diameter,
/// selection and subdivision rules. The original `direct_l` is unchanged.
/// Stopping limitations and initial evaluation behavior match `nlopt_gn_direct`.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_direct_l(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
pub fn nlopt_gn_direct_l(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  magic_epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
) -> NloptDirectSolution raise {
  nlopt_direct_impl(
    objective,
    lower,
    upper,
    true,
    true,
    None,
    magic_epsilon,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
  )
}

///|
/// Seeded NLopt-derived scaled `NLOPT_GN_DIRECT_L_RAND`. Uses NLopt 2.11.0's
/// MT19937 stream, seeded by the low 32 bits of `seed`, to choose a longest
/// side when several are tied. Each call owns its stream, unlike NLopt's
/// thread-local global stream. Stopping limitations match `nlopt_gn_direct`.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_direct_l_rand(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
pub fn nlopt_gn_direct_l_rand(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64,
  magic_epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
) -> NloptDirectSolution raise {
  nlopt_direct_impl(
    objective,
    lower,
    upper,
    true,
    true,
    Some(@rng.nlopt_mt19937(seed)),
    magic_epsilon,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
  )
}

///|
/// NLopt-derived unscaled `NLOPT_GN_DIRECT_NOSCAL`. In NLopt 2.11.0, the
/// unscaled variants all dispatch to the locally biased DIRECT-L rules.
/// Rectangle sizes and subdivision use physical coordinate widths.
/// Stopping limitations and initial evaluation behavior match `nlopt_gn_direct`.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_direct_noscal(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
pub fn nlopt_gn_direct_noscal(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  magic_epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
) -> NloptDirectSolution raise {
  nlopt_direct_impl(
    objective,
    lower,
    upper,
    true,
    false,
    None,
    magic_epsilon,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
  )
}

///|
/// NLopt-derived unscaled `NLOPT_GN_DIRECT_L_NOSCAL` and
/// `NLOPT_GN_DIRECT_L_RAND_NOSCAL`. NLopt 2.11.0 dispatches both to the same
/// deterministic local-bias rules, without consuming random numbers.
/// Rectangle sizes and subdivision use physical coordinate widths.
/// Stopping limitations and initial evaluation behavior match `nlopt_gn_direct`.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_direct_l_noscal(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is StopValue)
/// }
/// ```
#alias(nlopt_gn_direct_l_rand_noscal)
pub fn nlopt_gn_direct_l_noscal(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  magic_epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  absolute_step_tolerances? : Array[Double],
) -> NloptDirectSolution raise {
  nlopt_direct_impl(
    objective,
    lower,
    upper,
    true,
    false,
    None,
    magic_epsilon,
    max_iterations,
    max_evaluations,
    target_value,
    step_tolerance,
    value_tolerance,
    absolute_step_tolerances,
  )
}

///|
fn nlopt_direct_impl(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  locally_biased : Bool,
  scaled : Bool,
  random : @rng.NloptMt19937?,
  magic_epsilon : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
  step_tolerance : @common.Tolerance?,
  value_tolerance : @common.Tolerance?,
  absolute_step_tolerances : Array[Double]?,
) -> NloptDirectSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  @support.validate_tolerance(step_tolerance)
  @support.validate_tolerance(value_tolerance)
  if absolute_step_tolerances is Some(tolerances) &&
    (
      tolerances.length() != lower.length() ||
      tolerances.any(value => !value.is_finite() || value < 0.0) ||
      (step_tolerance is Some(tolerance) && tolerance.absolute > 0.0)
    ) {
    raise OptimizeError::InvalidInput("invalid DIRECT coordinate tolerances")
  }
  if !magic_epsilon.is_finite() || magic_epsilon < 0.0 {
    raise OptimizeError::InvalidInput("invalid DIRECT magic epsilon")
  }
  let (lo, hi, widths) = validate_box(lower, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  let center = axes.map(axis => {
    if scaled {
      0.5
    } else {
      0.5 * (lo[axis] + hi[axis])
    }
  })
  if center.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("DIRECT center overflow")
  }
  let initial_widths = axes.map(axis => if scaled { 1.0 } else { widths[axis] })
  let diameter = nlopt_direct_diameter(initial_widths[:], locally_biased)
  if !diameter.is_finite() {
    raise OptimizeError::NumericalFailure("DIRECT diameter overflow")
  }
  let run : NloptDirectRun = {
    objective,
    lower: lo,
    widths,
    axes,
    rectangles: [],
    locally_biased,
    scaled,
    random,
    max_evaluations,
    target_value,
    step_tolerance,
    absolute_step_tolerances: absolute_step_tolerances.map(values => {
      values.copy()
    }),
    best: lo.copy(),
    best_value: 0.0,
    evaluations: 0,
    age: 0,
    termination: FixedDomain,
  }
  let first = run.evaluate(center[:], false)
  let mut iterations = 0
  if !axes.is_empty() && max_iterations == 0 {
    run.termination = IterationLimit
  } else if !axes.is_empty() {
    let rectangle : NloptDirectRectangle = {
      center,
      width: initial_widths,
      value: first,
      diameter,
      age: run.age,
    }
    run.age += 1
    run.rectangles.push(rectangle)
    try {
      run.divide(rectangle)
      iterations += 1
      for ;; {
        if iterations >= max_iterations {
          run.termination = IterationLimit
          break
        }
        let previous_value = run.best_value
        let hull = nlopt_direct_hull(run.rectangles[:], locally_biased)
        let mut divided = false
        let mut small = true
        let mut epsilon = magic_epsilon
        for ;; {
          let mut i = 0
          while i < hull.length() {
            let current = hull[i]
            let mut left = i - 1
            while left >= 0 && hull[left].diameter == current.diameter {
              left -= 1
            }
            let mut right = i + 1
            while right < hull.length() &&
                  hull[right].diameter == current.diameter {
              right += 1
            }
            let mut slope : Double? = None
            if left >= 0 {
              slope = Some(
                (current.value - hull[left].value) /
                (current.diameter - hull[left].diameter),
              )
            }
            if right < hull.length() {
              let right_slope = (current.value - hull[right].value) /
                (current.diameter - hull[right].diameter)
              slope = Some(
                match slope {
                  Some(value) => value.max(right_slope)
                  None => right_slope
                },
              )
            }
            if right == hull.length() ||
              (
                slope is Some(k) &&
                current.value - k * current.diameter <=
                run.best_value - epsilon * run.best_value.abs()
              ) {
              run.divide(current)
              divided = true
              small = small && run.small(current.width[:])
            }
            i = if locally_biased { right } else { i + 1 }
          }
          if divided {
            break
          }
          if epsilon != 0.0 {
            epsilon = 0.0
          } else {
            run.divide(hull[hull.length() - 1])
            small = false
            break
          }
        }
        iterations += 1
        if small {
          run.termination = ParameterTolerance
          break
        }
        if run.best_value < previous_value {
          let difference = (run.best_value - previous_value).abs()
          let target_met = target_value is Some(target) &&
            run.best_value <= target
          let function_met = match value_tolerance {
            Some(tolerance) =>
              difference < tolerance.absolute ||
              difference <
              tolerance.relative *
              (run.best_value.abs() + previous_value.abs()) *
              0.5 ||
              (tolerance.relative > 0.0 && run.best_value == previous_value)
            None => false
          }
          if target_met || function_met {
            run.termination = FunctionTolerance
            break
          }
        }
      }
    } catch {
      NloptDirectStop => ()
      error => raise error
    }
  }
  {
    x: run.best,
    value: run.best_value,
    iterations,
    evaluations: run.evaluations,
    termination: run.termination,
  }
}
