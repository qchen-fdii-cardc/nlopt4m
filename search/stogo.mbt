// Box management is adapted from NLopt 2.11.0 src/algs/stogo/global.cc and
// tools.cc, Copyright (c) 1998 S. Zertchaninov and K. Madsen. The MIT
// license notice for this derivative is reproduced in stogo_local.mbt.

///|
priv struct StogoPoint {
  x : Array[Double]
  value : Double
}

///|
priv struct StogoBox {
  lower : Array[Double]
  upper : Array[Double]
  minima : Array[StogoPoint]
}

///|
priv struct StogoRun {
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise
  lower : Array[Double]
  upper : Array[Double]
  gradient_tolerance : Double
  local_max_iterations : Int32
  max_evaluations : Int32
  target_value : Double?
  mut best : StogoPoint?
  mut evaluations : Int32
}

///|
fn StogoRun::evaluate(
  self : StogoRun,
  x : ArrayView[Double],
) -> (Double, Array[Double], Double) raise {
  let (value, gradient, norm) = @support.evaluate(self.objective, x)
  self.evaluations += 1
  if self.best is None || (self.best is Some(best) && value < best.value) {
    self.best = Some({ x: x.to_owned(), value, })
  }
  (value, gradient, norm)
}

///|
fn StogoRun::stop(self : StogoRun) -> SearchTermination? {
  if self.best is Some(best) &&
    self.target_value is Some(target) &&
    best.value <= target {
    Some(TargetReached)
  } else if self.evaluations >= self.max_evaluations {
    Some(MaxEvaluations)
  } else {
    None
  }
}

///|
fn StogoRun::result(
  self : StogoRun,
  iterations : Int32,
  termination : SearchTermination,
) -> SearchSolution raise OptimizeError {
  guard self.best is Some(best) else {
    raise OptimizeError::NumericalFailure("StoGO has no evaluated point")
  }
  {
    x: best.x.copy(),
    value: best.value,
    iterations,
    evaluations: self.evaluations,
    termination,
  }
}

///|
fn stogo_inside(x : ArrayView[Double], box : StogoBox) -> Bool {
  for i in 0..<x.length() {
    if x[i] < box.lower[i] || x[i] > box.upper[i] {
      return false
    }
  }
  true
}

///|
fn stogo_near(
  x : ArrayView[Double],
  points : ArrayView[StogoPoint],
  tolerance : Double,
) -> Bool {
  for point in points {
    let distance = x.mapi((i, value) => value - point.x[i])
    if @linalg.gradient_norm(distance[:]) <= tolerance {
      return true
    }
  }
  false
}

///|
fn stogo_split(box : StogoBox) -> (StogoBox, StogoBox)? {
  let n = box.lower.length()
  let mut axis = -1
  let mut max_width = 0.0
  for i in 0..<n {
    let width = box.upper[i] - box.lower[i]
    if width > max_width {
      axis = i
      max_width = width
    }
  }
  if axis < 0 {
    return None
  }
  let mut cut = box.lower[axis] + 0.5 * max_width
  if box.minima.length() > 1 {
    let count = box.minima.length().to_double()
    let mut best_dispersion = 0.0
    for i in 0..<n {
      let mean = box.minima.fold(init=0.0, (sum, point) => {
        sum + point.x[i] / count
      })
      let differences = box.minima.map(point => point.x[i] - mean)
      let dispersion = @linalg.gradient_norm(differences[:])
      if dispersion > best_dispersion &&
        mean > box.lower[i] &&
        mean < box.upper[i] {
        best_dispersion = dispersion
        axis = i
        cut = mean
      }
    }
  }
  if cut <= box.lower[axis] || cut >= box.upper[axis] {
    return None
  }
  let left : StogoBox = {
    lower: box.lower.copy(),
    upper: box.upper.copy(),
    minima: [],
  }
  let right : StogoBox = {
    lower: box.lower.copy(),
    upper: box.upper.copy(),
    minima: [],
  }
  left.upper[axis] = cut
  right.lower[axis] = cut
  for point in box.minima {
    if point.x[axis] <= cut {
      left.minima.push(point)
    } else {
      right.minima.push(point)
    }
  }
  Some((left, right))
}

///|
fn stogo_lower_estimate(
  box : StogoBox,
  max_gradient : Double,
) -> Double raise OptimizeError {
  let mut result = box.minima[0].value
  for i in 0..<box.minima.length() {
    result = result.min(box.minima[i].value)
    for j in 0..<i {
      let a = box.minima[i]
      let b = box.minima[j]
      let distance = a.x.mapi((k, value) => value - b.x[k])
      let estimate = 0.5 * a.value +
        0.5 * b.value -
        0.5 * max_gradient * @linalg.gradient_norm(distance[:])
      if !estimate.is_finite() {
        raise OptimizeError::NumericalFailure("StoGO lower estimate overflow")
      }
      result = result.min(estimate)
    }
  }
  result
}

///|
fn stogo_box_value(box : StogoBox) -> Double? {
  if box.minima.is_empty() {
    None
  } else {
    Some(
      box.minima.fold(init=box.minima[0].value, (best, point) => {
        best.min(point.value)
      }),
    )
  }
}

///|
fn stogo_best_box(boxes : Array[StogoBox]) -> StogoBox {
  let mut best = 0
  for i in 1..<boxes.length() {
    match (stogo_box_value(boxes[i]), stogo_box_value(boxes[best])) {
      (Some(a), Some(b)) if a < b => best = i
      (Some(_), None) => best = i
      _ => ()
    }
  }
  boxes.swap(best, boxes.length() - 1)
  boxes.pop().unwrap()
}

///|
fn stogo_search(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed : UInt64,
  random_points : Int32,
  gradient_tolerance : Double,
  cluster_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  local_max_iterations : Int32,
  target_value : Double?,
) -> SearchSolution raise {
  validate_search_limits(max_iterations, max_evaluations, target_value)
  if random_points < 0 ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    !cluster_tolerance.is_finite() ||
    cluster_tolerance < 0.0 ||
    local_max_iterations < 1 {
    raise OptimizeError::InvalidInput("invalid StoGO options")
  }
  let (lo, hi, widths) = validate_box(lower, lower, upper)
  let run : StogoRun = {
    objective,
    lower: lo.copy(),
    upper: hi.copy(),
    gradient_tolerance,
    local_max_iterations,
    max_evaluations,
    target_value,
    best: None,
    evaluations: 0,
  }
  let initial : StogoBox = { lower: lo, upper: hi, minima: [], }
  let random = population_rng(seed, false)
  let pending = [initial]
  let deferred : Array[StogoBox] = []
  let mut iterations = 0
  while iterations < max_iterations {
    if pending.is_empty() {
      for box in deferred {
        if stogo_split(box) is Some((left, right)) {
          pending.push(left)
          pending.push(right)
        }
      }
      deferred.clear()
      if pending.is_empty() {
        break
      }
    }
    let box = stogo_best_box(pending)
    let center = box.lower.mapi((i, value) => {
      value + 0.5 * (box.upper[i] - value)
    })
    let starts = [center]
    for i in 0..<widths.length() {
      let width = box.upper[i] - box.lower[i]
      if width > 0.0 {
        for sign in [-1.0, 1.0] {
          let point = center.copy()
          point[i] += sign * 0.3 * width
          starts.push(point)
        }
      }
    }
    for _ in 0..<random_points {
      starts.push(
        box.lower.mapi((i, value) => {
          value + random.double() * (box.upper[i] - value)
        }),
      )
    }
    let mut outside = 0
    let mut max_gradient = 0.0
    for start in starts {
      if !stogo_near(start[:], box.minima[:], cluster_tolerance) {
        let result = stogo_local_search(run, box, start)
        max_gradient = max_gradient.max(result.max_gradient)
        if result.status is Outside {
          outside += 1
        } else if result.status is Stationary &&
          !stogo_near(result.x[:], box.minima[:], cluster_tolerance) {
          box.minima.push({ x: result.x, value: result.value, })
        }
        if run.stop() is Some(reason) {
          return run.result(iterations, reason)
        }
      }
    }
    iterations += 1
    let defer_box = if box.minima.is_empty() {
      true
    } else if box.minima.length() == 1 && outside == 0 {
      true
    } else if box.minima.length() > 1 && run.best is Some(best) {
      stogo_lower_estimate(box, max_gradient) > best.value
    } else {
      false
    }
    if defer_box {
      deferred.push(box)
    } else if stogo_split(box) is Some((left, right)) {
      pending.push(left)
      pending.push(right)
    }
  }
  if run.best is None {
    let x = lower.mapi((i, value) => value + 0.5 * widths[i])
    let _ = run.evaluate(x[:])
    if run.stop() is Some(reason) {
      return run.result(iterations, reason)
    }
  }
  run.result(
    iterations,
    if iterations >= max_iterations {
      MaxIterations
    } else {
      Stagnated
    },
  )
}

///|
/// Deterministic gradient-based global search over a finite box. The search
/// bisects boxes, runs BFGS dogleg trust-region searches from their centers
/// and axis-offset points, clusters stationary points, and revisits deferred
/// boxes. Estimated lower bounds are heuristic and do not certify optimality.
///
/// The returned best point includes rejected local-search trials. Bounds are
/// enforced by projecting dogleg trials; fixed coordinates are supported.
/// `iterations` counts completed box searches, while `evaluations` counts all
/// objective/gradient callbacks, including partial local searches.
///
/// This independent StoGO variant differs from NLopt in bound handling,
/// initialization, clustering, numerical safeguards and stopping rules.
///
/// ```mbt check
/// test {
///   let result = @search.stogo(
///     x => ((x[0] - 0.3) * (x[0] - 0.3), [2.0 * (x[0] - 0.3)]),
///     [-1.0],
///     [1.0],
///     target_value=1.0e-8,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn stogo(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-4,
  cluster_tolerance~ : Double = 0.1,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  local_max_iterations~ : Int32 = 100,
  target_value? : Double,
) -> SearchSolution raise {
  stogo_search(
    objective, lower, upper, 0UL, 0, gradient_tolerance, cluster_tolerance, max_iterations,
    max_evaluations, local_max_iterations, target_value,
  )
}

///|
/// StoGO search with additional uniformly sampled starts per box.
/// The seed controls nlopt4m's generator and does not reproduce NLopt's
/// random stream. The deterministic starts are retained in every box.
///
/// ```mbt check
/// test {
///   let result = @search.stogo_rand(
///     x => ((x[0] - 0.3) * (x[0] - 0.3), [2.0 * (x[0] - 0.3)]),
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-8,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn stogo_rand(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  random_points~ : Int32 = 2,
  gradient_tolerance~ : Double = 1.0e-4,
  cluster_tolerance~ : Double = 0.1,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  local_max_iterations~ : Int32 = 100,
  target_value? : Double,
) -> SearchSolution raise {
  if random_points < 1 {
    raise OptimizeError::InvalidInput("random StoGO requires a random start")
  }
  stogo_search(
    objective, lower, upper, seed, random_points, gradient_tolerance, cluster_tolerance,
    max_iterations, max_evaluations, local_max_iterations, target_value,
  )
}
