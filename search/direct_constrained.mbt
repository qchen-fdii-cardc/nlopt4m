///|
/// Result of a DIRECT-style inequality-constrained search.
/// Violation is the norm of inequality residuals beyond `constraint_tolerance`.
#derive(Debug)
pub(all) struct DirectConstrainedSolution {
  x : Array[Double]
  value : Double
  violation : Double
  feasible : Bool
  iterations : Int32
  evaluations : Int32
  termination : SearchTermination
}

///|
priv struct ConstrainedDirectRectangle {
  rectangle : DirectRectangle
  state : ValueConstraints
  violation : Double
}

///|
priv struct ConstrainedDirectRun {
  objective : (ArrayView[Double]) -> ValueConstraints raise
  tolerance : Double
  counts : (Int32, Int32)
  max_evaluations : Int32
  target_value : Double?
  mut best_x : Array[Double]
  mut best_value : Double
  mut best_violation : Double
  mut evaluations : Int32
}

///|
fn ConstrainedDirectRun::evaluate(
  self : ConstrainedDirectRun,
  x : Array[Double],
) -> (ValueConstraints, Double) raise {
  let (state, violation) = checked_value_constraints(
    self.objective,
    x[:],
    self.tolerance,
    Some(self.counts),
  )
  self.evaluations += 1
  if constrained_value_better(
      state.value,
      violation,
      self.best_value,
      self.best_violation,
    ) {
    self.best_x = x.copy()
    self.best_value = state.value
    self.best_violation = violation
  }
  (state, violation)
}

///|
fn ConstrainedDirectRun::stop(
  self : ConstrainedDirectRun,
) -> SearchTermination? {
  if self.target_value is Some(target) &&
    self.best_violation == 0.0 &&
    self.best_value <= target {
    Some(TargetReached)
  } else if self.evaluations >= self.max_evaluations {
    Some(MaxEvaluations)
  } else {
    None
  }
}

///|
fn ConstrainedDirectRun::result(
  self : ConstrainedDirectRun,
  iterations : Int32,
  termination : SearchTermination,
) -> DirectConstrainedSolution {
  {
    x: self.best_x,
    value: self.best_value,
    violation: self.best_violation,
    feasible: self.best_violation == 0.0,
    iterations,
    evaluations: self.evaluations,
    termination,
  }
}

///|
fn constrained_direct_scores(
  rectangles : ArrayView[ConstrainedDirectRectangle],
  widths : ArrayView[Double],
) -> Double raise OptimizeError {
  let mut highest : Double? = None
  let mut lowest : Double? = None
  for item in rectangles {
    if item.violation == 0.0 {
      highest = Some(
        match highest {
          Some(value) => value.max(item.state.value)
          None => item.state.value
        },
      )
      lowest = Some(
        match lowest {
          Some(value) => value.min(item.state.value)
          None => item.state.value
        },
      )
      item.rectangle.value = item.state.value
    }
  }
  guard highest is Some(highest) && lowest is Some(lowest) else {
    for item in rectangles {
      item.rectangle.value = 0.0
    }
    return 0.0
  }
  let fallback = highest + (1.0e-6 * highest.abs()).max(1.0)
  if !fallback.is_finite() {
    raise OptimizeError::NumericalFailure("DIRECT infeasible score overflow")
  }
  for item in rectangles {
    if item.violation > 0.0 {
      let mut nearest : Double? = None
      for neighbor in rectangles {
        if neighbor.violation == 0.0 {
          let mut nearby = true
          for i in 0..<widths.length() {
            if widths[i] > 0.0 &&
              (neighbor.rectangle.center[i] - item.rectangle.center[i]).abs() /
              widths[i] >
              2.0 * item.rectangle.half[i] {
              nearby = false
              break
            }
          }
          if nearby {
            nearest = Some(
              match nearest {
                Some(value) => value.min(neighbor.state.value)
                None => neighbor.state.value
              },
            )
          }
        }
      }
      item.rectangle.value = match nearest {
        Some(value) => value + 1.0e-6 * value.abs()
        None => fallback
      }
      if !item.rectangle.value.is_finite() {
        raise OptimizeError::NumericalFailure(
          "DIRECT infeasible score overflow",
        )
      }
    }
  }
  lowest
}

///|
fn constrained_direct_selected(
  rectangles : ArrayView[ConstrainedDirectRectangle],
  best_score : Double,
  epsilon : Double,
  locally_biased : Bool,
  has_feasible : Bool,
) -> Array[Int32] raise OptimizeError {
  if has_feasible {
    let raw = rectangles.map(item => item.rectangle)
    return direct_selected(raw[:], best_score, epsilon, locally_biased)
  }
  let selected = []
  let mut largest = 0.0
  for i, item in rectangles {
    let rectangle = item.rectangle
    if rectangle.splittable {
      let size = direct_size(rectangle.half[:], locally_biased)
      if size > largest {
        largest = size
        selected.clear()
        selected.push(i)
      } else if size == largest && size > 0.0 && !locally_biased {
        selected.push(i)
      }
    }
  }
  selected
}

///|
priv struct ConstrainedDirectSplit {
  dimension : Int32
  negative : ConstrainedDirectRectangle
  positive : ConstrainedDirectRectangle
}

///|
fn constrained_direct_search(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  locally_biased : Bool,
  epsilon : Double,
  constraint_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  target_value : Double?,
) -> DirectConstrainedSolution raise {
  if !epsilon.is_finite() ||
    epsilon < 0.0 ||
    !constraint_tolerance.is_finite() ||
    constraint_tolerance < 0.0 {
    raise OptimizeError::InvalidInput("invalid constrained DIRECT options")
  }
  validate_search_limits(max_iterations, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(lower, lower, upper)
  let center = lo.mapi((i, value) => value + 0.5 * widths[i])
  let (first, violation) = checked_value_constraints(
    objective,
    center[:],
    constraint_tolerance,
    None,
  )
  if !first.equalities.is_empty() {
    raise OptimizeError::InvalidInput(
      "constrained DIRECT does not support equality constraints",
    )
  }
  let run : ConstrainedDirectRun = {
    objective,
    tolerance: constraint_tolerance,
    counts: (0, first.inequalities.length()),
    max_evaluations,
    target_value,
    best_x: center.copy(),
    best_value: first.value,
    best_violation: violation,
    evaluations: 1,
  }
  let rectangles : Array[ConstrainedDirectRectangle] = [
    {
      rectangle: {
        center,
        half: widths.map(width => if width > 0.0 { 0.5 } else { 0.0 }),
        value: first.value,
        splittable: true,
      },
      state: first,
      violation,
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
    let best_score = constrained_direct_scores(rectangles[:], widths[:])
    let selected = constrained_direct_selected(
      rectangles[:],
      best_score,
      epsilon,
      locally_biased,
      run.best_violation == 0.0,
    )
    if selected.is_empty() {
      return run.result(iterations, Stagnated)
    }
    let mut divided = false
    for index in selected {
      let rectangle = rectangles[index].rectangle
      let candidates = direct_candidates(
        rectangle,
        lo[:],
        hi[:],
        widths[:],
        true,
        None,
      )
      if candidates.is_empty() {
        rectangle.splittable = false
        continue
      }
      let splits : Array[ConstrainedDirectSplit] = []
      for (dimension, negative, positive) in candidates {
        let (negative_state, negative_violation) = run.evaluate(negative)
        if run.stop() is Some(reason) {
          return run.result(iterations, reason)
        }
        let (positive_state, positive_violation) = run.evaluate(positive)
        if run.stop() is Some(reason) {
          return run.result(iterations, reason)
        }
        splits.push({
          dimension,
          negative: {
            rectangle: {
              center: negative,
              half: [],
              value: negative_state.value,
              splittable: true,
            },
            state: negative_state,
            violation: negative_violation,
          },
          positive: {
            rectangle: {
              center: positive,
              half: [],
              value: positive_state.value,
              splittable: true,
            },
            state: positive_state,
            violation: positive_violation,
          },
        })
      }
      splits.sort_by((a, b) => {
        let a_feasible = a.negative.violation == 0.0 ||
          a.positive.violation == 0.0
        let b_feasible = b.negative.violation == 0.0 ||
          b.positive.violation == 0.0
        if a_feasible != b_feasible {
          if a_feasible {
            -1
          } else {
            1
          }
        } else if a_feasible {
          let av = if a.negative.violation == 0.0 {
            if a.positive.violation == 0.0 {
              a.negative.state.value.min(a.positive.state.value)
            } else {
              a.negative.state.value
            }
          } else {
            a.positive.state.value
          }
          let bv = if b.negative.violation == 0.0 {
            if b.positive.violation == 0.0 {
              b.negative.state.value.min(b.positive.state.value)
            } else {
              b.negative.state.value
            }
          } else {
            b.positive.state.value
          }
          let order = av.compare(bv)
          if order == 0 {
            a.dimension.compare(b.dimension)
          } else {
            order
          }
        } else {
          a.dimension.compare(b.dimension)
        }
      })
      for split in splits {
        rectangle.half[split.dimension] /= 3.0
        split.negative.rectangle.half.append(rectangle.half[:])
        split.positive.rectangle.half.append(rectangle.half[:])
        rectangles.push(split.negative)
        rectangles.push(split.positive)
      }
      divided = true
    }
    if divided {
      iterations += 1
    }
  }
}

///|
/// DIRECT-style search over a finite box with nonlinear inequalities
/// `g(x)>=0`. Equality constraints are not supported. The callback provides
/// an objective value and all constraint values together.
///
/// Infeasible rectangle centers receive a score based on nearby feasible
/// centers, or the largest observed feasible value plus a scale-aware margin.
/// Before the first feasible point, the largest rectangles are subdivided,
/// with one rectangle selected in the locally biased variant. Only feasible
/// points can meet `target_value`; otherwise the least-violating point is
/// returned. This independent method does not reproduce NLopt ORIG_DIRECT.
///
/// ```mbt check
/// test {
///   let result = @search.direct_constrained(
///     x => { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], },
///     [0.0],
///     [1.0],
///     target_value=0.26,
///   )
///   assert_true(result.feasible)
///   assert_true(result.termination is TargetReached)
/// }
/// ```
pub fn direct_constrained(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  epsilon~ : Double = 0.0,
  constraint_tolerance~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> DirectConstrainedSolution raise {
  constrained_direct_search(
    objective, lower, upper, false, epsilon, constraint_tolerance, max_iterations,
    max_evaluations, target_value,
  )
}

///|
/// Locally biased variant of `direct_constrained`. It selects at most one
/// rectangle per longest-side group. All other behavior is shared.
pub fn direct_l_constrained(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  epsilon~ : Double = 0.0,
  constraint_tolerance~ : Double = 0.0,
  max_iterations~ : Int32 = 2000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> DirectConstrainedSolution raise {
  constrained_direct_search(
    objective, lower, upper, true, epsilon, constraint_tolerance, max_iterations,
    max_evaluations, target_value,
  )
}
