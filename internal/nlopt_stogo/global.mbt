// Adapted from NLopt 2.11.0 src/algs/stogo/global.cc and stogo.cc.
// Copyright (c) 1998 S. Zertchaninov and K. Madsen.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum Stop {
  EvaluationLimit
  TargetReached
  BoxLimit
}

///|
#derive(Debug)
pub(all) struct Solution {
  best : Trial
  evaluations : Int32
  boxes : Int32
  stop : Stop
}

///|
/// Run the original StoGO global search on a nondegenerate finite box.
pub fn minimize(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  random_count~ : Int32,
  seed~ : UInt64,
  max_evaluations~ : Int32,
  max_boxes~ : Int32,
  target_value? : Double,
) -> Solution raise {
  let domain : Box = {
    lower: lower.to_owned(),
    upper: upper.to_owned(),
    trials: [],
  }
  validate_box(domain)
  let n = lower.length()
  if random_count < 0 ||
    max_evaluations <= 0 ||
    max_boxes <= 0 ||
    (target_value is Some(value) && !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid StoGO search limit")
  }
  for i in 0..<n {
    if lower[i] >= upper[i] {
      raise @common.OptimizeError::InvalidInput(
        "StoGO requires free dimensions",
      )
    }
  }
  let deterministic = if random_count.to_int64() >= 2L * n.to_int64() + 1L {
    0
  } else {
    (2L * n.to_int64() + 1L - random_count.to_int64()).to_int()
  }
  let random = @rng.nlopt_mt19937(seed)
  let pending : Array[Box] = [
    { lower: domain.lower.copy(), upper: domain.upper.copy(), trials: [], },
  ]
  let garbage : Array[Box] = []
  let best : Ref[Trial?] = Ref(None)
  let mut evaluations = 0
  let mut boxes = 0
  let mut fbound = 1.7976931348623157e308
  let mut stop : Stop = BoxLimit
  while boxes < max_boxes {
    if pending.is_empty() {
      while !garbage.is_empty() {
        let box = heap_pop(garbage)
        let (left, right) = split(box)
        heap_push(pending, left)
        heap_push(pending, right)
      }
      if pending.is_empty() {
        raise @common.OptimizeError::NumericalFailure("StoGO has no boxes")
      }
    }
    let box = heap_pop(pending)
    boxes += 1
    // Upstream draws random starts first, but consumes the regular stack first.
    let random_starts = random_samples(box, random_count, random)
    let starts = regular_samples(box, deterministic)
    for x in random_starts {
      starts.push(x)
    }
    let mut maxgrad = 0.0
    let mut outside = 0
    for start in starts {
      let local_result = local_search(
        x => {
          let (value, gradient) = checked_evaluation(objective, x)
          if value < 1.7976931348623157e308 &&
            inside(domain, x) &&
            (
              best.val is None ||
              (best.val is Some(previous) && value < previous.value)
            ) {
            best.val = Some({ x: x.to_owned(), value, })
          }
          (value, gradient)
        },
        box,
        domain,
        { x: start, value: 1.7976931348623157e308, },
        maxgrad,
        remaining_evaluations=max_evaluations - evaluations,
      )
      evaluations += local_result.evaluations
      maxgrad = local_result.max_gradient
      match local_result.status {
        Outside => outside += 1
        New => {
          box.trials.push(local_result.trial)
          if target_value is Some(target) &&
            local_result.trial.value <= fbound + 1.0e-4 &&
            local_result.trial.value <= box_minimum(box) + 1.0e-4 &&
            local_result.trial.value < target {
            break
          }
        }
        EvaluationLimit => break
        Old | IterationLimit => ()
      }
    }
    let count = box.trials.length()
    if count == 0 ||
      (count == 1 && outside == 0) ||
      (count > 1 && lower_bound(box, maxgrad) > fbound) {
      heap_push(garbage, box)
    } else {
      let (left, right) = split(box)
      heap_push(pending, left)
      heap_push(pending, right)
    }
    fbound = fbound.min(box_minimum(box))
    if best.val is Some(trial) &&
      target_value is Some(target) &&
      trial.value < target {
      stop = TargetReached
      break
    }
    if evaluations >= max_evaluations {
      stop = EvaluationLimit
      break
    }
  }
  guard best.val is Some(trial) else {
    raise @common.OptimizeError::NumericalFailure(
      "StoGO has no evaluated point",
    )
  }
  { best: trial, evaluations, boxes, stop, }
}
