///|
/// Line-search strategy for local gradient-based minimization.
#derive(Debug, Eq)
pub(all) enum LineSearch {
  Armijo
  StrongWolfe
}

///|
priv suberror LocalBudget {
  Exhausted
}

///|
fn local_trial(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  x : ArrayView[Double],
  direction : ArrayView[Double],
  alpha : Double,
  evaluations : Ref[Int32],
  max_evaluations : Int32,
) -> (Array[Double], Double, Array[Double], Double) raise {
  if evaluations.val >= max_evaluations {
    raise LocalBudget::Exhausted
  }
  let candidate = x.mapi((i, coordinate) => coordinate + alpha * direction[i])
  if candidate.any(coordinate => !coordinate.is_finite()) {
    raise OptimizeError::NumericalFailure("trial point is not finite")
  }
  let mut changed = false
  for i in 0..<candidate.length() {
    if candidate[i] != x[i] {
      changed = true
      break
    }
  }
  if !changed {
    raise OptimizeError::LineSearchFailed
  }
  let (value, gradient, norm) = evaluate(objective, candidate[:])
  evaluations.val += 1
  (candidate, value, gradient, norm)
}

///|
fn local_line_search(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  x : ArrayView[Double],
  value : Double,
  gradient : ArrayView[Double],
  direction : ArrayView[Double],
  slope : Double,
  strategy : LineSearch,
  evaluations : Ref[Int32],
  max_evaluations : Int32,
) -> (Array[Double], Double, Array[Double], Double)? raise {
  try {
    match strategy {
      Armijo => {
        let mut step = 1.0
        for _ in 0..<64 {
          let trial = local_trial(
            objective, x, direction, step, evaluations, max_evaluations,
          )
          if trial.1 < value && trial.1 <= value - 1.0e-4 * step * slope {
            return Some(trial)
          }
          step *= 0.5
        }
        raise OptimizeError::LineSearchFailed
      }
      StrongWolfe => {
        let remaining = max_evaluations - evaluations.val
        let limit = if remaining <= 80 { remaining + 1 } else { 80 }
        let result = strong_wolfe(
          value,
          gradient,
          direction,
          alpha => {
            let trial = local_trial(
              objective, x, direction, alpha, evaluations, max_evaluations,
            )
            (trial.1, trial.2)
          },
          max_evaluations=limit,
        )
        let point = x.mapi((i, coordinate) => {
          coordinate + result.alpha * direction[i]
        })
        let norm = gradient_norm(result.gradient[:])
        if !norm.is_finite() {
          raise OptimizeError::NumericalFailure("gradient norm overflow")
        }
        Some((point, result.value, result.gradient, norm))
      }
    }
  } catch {
    LocalBudget::Exhausted => None
    error => raise error
  }
}
