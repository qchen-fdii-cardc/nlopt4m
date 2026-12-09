// Adapted from NLopt 2.11.0 src/algs/direct/DIRsubrout.c.
// Copyright (c) 1999, 2000, 2001 North Carolina State University.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug)
pub(all) struct Candidate {
  id : Int32
  level : Int32
  size : Double
  value : Double
  flag : Int32
}

///|
/// Select upstream potentially optimal level heads in their original order.
/// `unscored` is the head of the separate undefined-value list.
pub fn choose(
  candidates : ArrayView[Candidate],
  best_value : Double,
  relative_epsilon : Double,
  absolute_epsilon : Double,
  no_feasible~ : Bool,
  unscored? : Candidate,
) -> Array[Candidate] raise @common.OptimizeError {
  if (!no_feasible && !best_value.is_finite()) ||
    !relative_epsilon.is_finite() ||
    !absolute_epsilon.is_finite() ||
    relative_epsilon < 0.0 ||
    absolute_epsilon < 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid original DIRECT selection",
    )
  }
  for i, candidate in candidates {
    if candidate.id < 0 ||
      candidate.level < 0 ||
      !candidate.size.is_finite() ||
      candidate.size <= 0.0 ||
      (if no_feasible || candidate.flag > 0 {
        candidate.value.is_nan() || candidate.value == -(1.0 / 0.0)
      } else {
        !candidate.value.is_finite()
      }) ||
      (
        i > 0 &&
        (
          candidates[i - 1].level >= candidate.level ||
          candidates[i - 1].size <= candidate.size
        )
      ) {
      raise @common.OptimizeError::InvalidInput(
        "invalid original DIRECT candidates",
      )
    }
  }
  if unscored is Some(candidate) && (candidate.id < 0 || candidate.level < 0) {
    raise @common.OptimizeError::InvalidInput(
      "invalid original DIRECT unscored candidate",
    )
  }
  if no_feasible {
    if candidates.is_empty() {
      raise @common.OptimizeError::NumericalFailure(
        "original DIRECT has no level head",
      )
    }
    return [candidates[0]]
  }
  let retained = Array::make(candidates.length(), true)
  let threshold = (best_value - relative_epsilon * best_value.abs()).min(
    best_value - absolute_epsilon,
  )
  for offset in 0..<candidates.length() {
    let j = candidates.length() - offset - 1
    let current = candidates[j]
    let mut lower = 1.0 / 0.0
    let mut greater = 0.0
    for i in 0..<j {
      let other = candidates[i]
      if retained[i] && other.flag <= 1 {
        let slope = (other.value - current.value) / (other.size - current.size)
        if slope <= 0.0 {
          retained[j] = false
          break
        }
        if slope < lower {
          lower = slope
        }
      }
    }
    if retained[j] {
      for i in (j + 1)..<candidates.length() {
        let other = candidates[i]
        if retained[i] && other.flag <= 1 {
          let slope = (other.value - current.value) /
            (other.size - current.size)
          if slope <= 0.0 {
            retained[j] = false
            break
          }
          if slope > greater {
            greater = slope
          }
        }
      }
    }
    if retained[j] &&
      (greater > lower || current.value - lower * current.size > threshold) {
      retained[j] = false
    }
  }
  let selected = [
    for i in 0..<candidates.length() if retained[i] => candidates[i]
  ]
  if unscored is Some(candidate) {
    selected.push(candidate)
  }
  selected
}

///|
/// Add equal-valued rectangles from each selected level, as original DIRECT does.
pub fn append_ties(
  selected : ArrayView[Candidate],
  groups : ArrayView[Array[Candidate]],
  capacity : Int32,
) -> Array[Candidate] raise @common.OptimizeError {
  if capacity < selected.length() {
    raise @common.OptimizeError::NumericalFailure(
      "original DIRECT selection capacity exceeded",
    )
  }
  let result = selected.to_owned()
  for candidate in selected {
    let mut group : Array[Candidate]? = None
    for entries in groups {
      if !entries.is_empty() && entries[0].level == candidate.level {
        group = Some(entries)
        break
      }
    }
    guard group is Some(entries) else {
      raise @common.OptimizeError::InvalidInput(
        "original DIRECT selection has no level list",
      )
    }
    let head = entries[0]
    for i in 1..<entries.length() {
      let next = entries[i]
      if next.level != head.level ||
        next.value.is_nan() ||
        next.value == -(1.0 / 0.0) {
        raise @common.OptimizeError::InvalidInput(
          "invalid original DIRECT level list",
        )
      }
      if !(next.value - head.value <= 1.0e-13) {
        break
      }
      if result.length() >= capacity {
        raise @common.OptimizeError::NumericalFailure(
          "original DIRECT selection capacity exceeded",
        )
      }
      result.push(next)
    }
  }
  result
}
