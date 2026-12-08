///|
priv struct DirectRectangle {
  center : Array[Double]
  half : Array[Double]
  mut value : Double
  mut splittable : Bool
}

///|
priv struct DirectGroup {
  radius : Double
  mut value : Double
}

///|
priv struct DirectSplit {
  dimension : Int32
  negative : Array[Double]
  positive : Array[Double]
  negative_value : Double
  positive_value : Double
}

///|
fn direct_radius(half : ArrayView[Double]) -> Double {
  let sizes = half.filter(value => value > 0.0)
  if sizes.is_empty() {
    return 0.0
  }
  sizes.sort_by((a, b) => a.compare(b))
  let scale = sizes[sizes.length() - 1]
  let mut squares = 0.0
  for size in sizes {
    let normalized = size / scale
    squares += normalized * normalized
  }
  scale * squares.sqrt()
}

///|
fn direct_size(half : ArrayView[Double], locally_biased : Bool) -> Double {
  if locally_biased {
    half.fold(init=0.0, (a, b) => a.max(b))
  } else {
    direct_radius(half)
  }
}

///|
fn direct_selected(
  rectangles : ArrayView[DirectRectangle],
  best : Double,
  epsilon : Double,
  locally_biased : Bool,
) -> Array[Int32] raise OptimizeError {
  let groups : Array[DirectGroup] = []
  let index : Map[Double, Int32] = Map([])
  for rectangle in rectangles {
    if rectangle.splittable {
      let radius = direct_size(rectangle.half[:], locally_biased)
      if !radius.is_finite() {
        raise OptimizeError::NumericalFailure("DIRECT rectangle size overflow")
      }
      if radius > 0.0 {
        match index.get(radius) {
          Some(i) => groups[i].value = groups[i].value.min(rectangle.value)
          None => {
            index[radius] = groups.length()
            groups.push({ radius, value: rectangle.value, })
          }
        }
      }
    }
  }
  let selected = Array::make(groups.length(), false)
  for i in 0..<groups.length() {
    let current = groups[i]
    // Intersect the slopes K > 0 for which this size is on the lower
    // envelope and meets the sufficient-improvement condition.
    let improvement = current.value - best + epsilon * best.abs()
    if !improvement.is_finite() {
      raise OptimizeError::NumericalFailure("DIRECT improvement overflow")
    }
    let mut lower = (improvement / current.radius).max(0.0)
    if !lower.is_finite() {
      raise OptimizeError::NumericalFailure("DIRECT slope overflow")
    }
    let mut upper : Double? = None
    for j in 0..<groups.length() {
      if i != j {
        let other = groups[j]
        let difference = current.value - other.value
        let slope = difference / (current.radius - other.radius)
        if !difference.is_finite() || !slope.is_finite() {
          raise OptimizeError::NumericalFailure("DIRECT slope overflow")
        }
        if current.radius > other.radius {
          lower = lower.max(slope)
        } else {
          upper = Some(
            match upper {
              Some(existing) => existing.min(slope)
              None => slope
            },
          )
        }
      }
    }
    selected[i] = match upper {
      Some(value) => value > 0.0 && lower <= value
      None => true
    }
  }
  let result = []
  for i, rectangle in rectangles {
    if rectangle.splittable {
      let radius = direct_size(rectangle.half[:], locally_biased)
      if index.get(radius) is Some(group) &&
        selected[group] &&
        rectangle.value == groups[group].value {
        result.push(i)
        if locally_biased {
          selected[group] = false
        }
      }
    }
  }
  result
}

///|
fn direct_candidates(
  rectangle : DirectRectangle,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  widths : ArrayView[Double],
  scaled : Bool,
  random : PopulationRandom?,
) -> Array[(Int32, Array[Double], Array[Double])] {
  let longest = rectangle.half.fold(init=0.0, (a, b) => a.max(b))
  let dimensions : Array[Int32] = []
  for i in 0..<widths.length() {
    if rectangle.half[i] > 0.0 &&
      (match random {
        Some(_) => longest - rectangle.half[i] <= 0.05 * longest
        None => rectangle.half[i] == longest
      }) {
      dimensions.push(i)
    }
  }
  let chosen = match random {
    Some(generator) =>
      if dimensions.is_empty() {
        None
      } else if dimensions.length() == 1 {
        Some(dimensions[0])
      } else {
        Some(dimensions[generator.int(limit=dimensions.length())])
      }
    None => None
  }
  let candidates : Array[(Int32, Array[Double], Array[Double])] = []
  for i in dimensions {
    if (match chosen {
        Some(value) => value == i
        None => true
      }) {
      let offset = if scaled {
        widths[i] * (rectangle.half[i] * (2.0 / 3.0))
      } else {
        rectangle.half[i] * (2.0 / 3.0)
      }
      let negative = rectangle.center.copy()
      let positive = rectangle.center.copy()
      negative[i] = (negative[i] - offset).clamp(min=lower[i], max=upper[i])
      positive[i] = (positive[i] + offset).clamp(min=lower[i], max=upper[i])
      if negative[i] == rectangle.center[i] ||
        positive[i] == rectangle.center[i] {
        candidates.clear()
        break
      }
      candidates.push((i, negative, positive))
    }
  }
  candidates
}

///|
/// Deterministic DIRECT-style global search on a finite box, scaled to the
/// unit hypercube. It starts at the box center and partitions potentially
/// optimal rectangles along their longest dimensions. `epsilon` is the
/// relative sufficient-improvement parameter; it defaults to zero.
///
/// The returned best includes evaluations from an interrupted subdivision.
/// Fixed coordinates are allowed; rectangles whose subdivisions cannot be
/// represented are skipped. The bounds are copied before calling the objective.
/// A target or stagnation is not a certificate of global optimality.
/// Callback errors propagate, non-finite objectives are rejected, and
/// numerical overflow in the selection calculation raises an error.
///
/// ```mbt check
/// test {
///   let result = @search.direct(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  direct_impl(
    objective,
    lower,
    upper,
    true,
    false,
    None,
    epsilon,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
/// Deterministic DIRECT-style search without rescaling the finite box.
/// Rectangles are selected and divided using their original coordinate
/// lengths, so differently scaled variables receive different weights.
/// The starting point, stopping rules, error behavior, and budget accounting
/// are otherwise the same as `direct`.
///
/// ```mbt check
/// test {
///   let result = @search.direct_noscal(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct_noscal(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  direct_impl(
    objective,
    lower,
    upper,
    false,
    false,
    None,
    epsilon,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
/// Locally biased DIRECT-style search on a box scaled to the unit hypercube.
/// Rectangles are grouped by their longest side and only one best rectangle
/// per size is selected. Ties are resolved by rectangle insertion order.
/// Rectangles are divided along all of their longest sides.
/// The remaining behavior and limits are the same as `direct`.
///
/// ```mbt check
/// test {
///   let result = @search.direct_l(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct_l(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  direct_impl(
    objective,
    lower,
    upper,
    true,
    true,
    None,
    epsilon,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
/// Locally biased DIRECT-style search using original coordinate lengths.
/// Selection uses the longest physical side and resolves ties in insertion
/// order. The remaining behavior and limits are the same as `direct_noscal`.
///
/// ```mbt check
/// test {
///   let result = @search.direct_l_noscal(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct_l_noscal(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  direct_impl(
    objective,
    lower,
    upper,
    false,
    true,
    None,
    epsilon,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
/// Seeded locally biased DIRECT-style search on the scaled box. Each selected
/// rectangle is divided along one uniformly chosen side within 5% of its
/// longest side. Rectangle-selection ties use insertion order. The seed uses
/// nlopt4m's random generator and does not reproduce NLopt's random stream.
///
/// ```mbt check
/// test {
///   let result = @search.direct_l_rand(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct_l_rand(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  direct_impl(
    objective,
    lower,
    upper,
    true,
    true,
    Some(population_rng(seed, false)),
    epsilon,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
/// Seeded locally biased DIRECT-style search using physical side lengths.
/// The random division rule and seed semantics are the same as `direct_l_rand`.
///
/// ```mbt check
/// test {
///   let result = @search.direct_l_rand_noscal(
///     x => (x[0] - 0.25) * (x[0] - 0.25),
///     [0.0],
///     [1.0],
///     seed=42UL,
///     target_value=1.0e-5,
///   )
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct_l_rand_noscal(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64 = 0UL,
  epsilon~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> SearchSolution raise {
  direct_impl(
    objective,
    lower,
    upper,
    false,
    true,
    Some(population_rng(seed, false)),
    epsilon,
    max_iterations,
    max_evaluations,
    target_value,
  )
}

///|
fn direct_impl(
  objective : (ArrayView[Double]) -> Double raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  scaled : Bool,
  locally_biased : Bool,
  random : PopulationRandom?,
  epsilon : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
) -> SearchSolution raise {
  if !epsilon.is_finite() || epsilon < 0.0 {
    raise OptimizeError::InvalidInput(
      "DIRECT epsilon must be finite and nonnegative",
    )
  }
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(lower, lower, upper)
  let center = lo.mapi((i, value) => value + widths[i] * 0.5)
  let initial = value_only(objective, center[:])
  let run : ValueSearch = {
    objective,
    max_evaluations,
    target_value,
    best: center.copy(),
    best_value: initial,
    evaluations: 1,
    observer: None,
    cancelled: false,
  }
  let rectangles : Array[DirectRectangle] = [
    {
      center,
      half: widths.map(width => {
        if scaled {
          if width > 0.0 {
            0.5
          } else {
            0.0
          }
        } else {
          width * 0.5
        }
      }),
      value: initial,
      splittable: true,
    },
  ]
  let mut iterations = 0
  for ;; {
    if run.stop() is Some(reason) {
      return run.result(iterations, reason)
    }
    if iterations >= max_iterations {
      return run.result(iterations, MaxIterations)
    }
    let selected = direct_selected(
      rectangles[:],
      run.best_value,
      epsilon,
      locally_biased,
    )
    if selected.is_empty() {
      return run.result(iterations, Stagnated)
    }
    let mut divided = false
    for index in selected {
      let rectangle = rectangles[index]
      let candidates = direct_candidates(
        rectangle,
        lo[:],
        hi[:],
        widths[:],
        scaled,
        random,
      )
      if candidates.is_empty() {
        rectangle.splittable = false
        continue
      }
      let splits : Array[DirectSplit] = []
      for (dimension, negative, positive) in candidates {
        let negative_value = run.evaluate(negative)
        if run.stop() is Some(reason) {
          return run.result(iterations, reason)
        }
        let positive_value = run.evaluate(positive)
        if run.stop() is Some(reason) {
          return run.result(iterations, reason)
        }
        splits.push({
          dimension,
          negative,
          positive,
          negative_value,
          positive_value,
        })
      }
      splits.sort_by((a, b) => {
        let order = a.negative_value
          .min(a.positive_value)
          .compare(b.negative_value.min(b.positive_value))
        if order == 0 {
          a.dimension.compare(b.dimension)
        } else {
          order
        }
      })
      for split in splits {
        rectangle.half[split.dimension] /= 3.0
        rectangles.push({
          center: split.negative,
          half: rectangle.half.copy(),
          value: split.negative_value,
          splittable: true,
        })
        rectangles.push({
          center: split.positive,
          half: rectangle.half.copy(),
          value: split.positive_value,
          splittable: true,
        })
      }
      divided = true
    }
    if divided {
      iterations += 1
    }
  }
}
