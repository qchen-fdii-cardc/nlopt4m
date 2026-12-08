// Adapted from NLopt 2.11.0 src/api/optimize.c.
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
/// Map one non-fixed, validated bounded coordinate into PRAXIS space.
pub fn inverse_bound(x : Double, lower : Double, upper : Double) -> Double {
  if lower.is_finite() && upper.is_finite() {
    let mid = (lower + upper) * 0.5
    let width = (upper - lower) * 0.5
    let value = ((x - mid) / width).max(-1.0 + 1.0e-12).min(1.0 - 1.0e-12)
    @math.atanh(value)
  } else if lower.is_finite() {
    if x > lower {
      (x - lower).sqrt()
    } else {
      0.0
    }
  } else if upper.is_finite() {
    if x < upper {
      (upper - x).sqrt()
    } else {
      0.0
    }
  } else {
    x
  }
}

///|
/// Map one non-fixed PRAXIS coordinate back to its validated bounds.
pub fn apply_bound(x : Double, lower : Double, upper : Double) -> Double {
  if lower.is_finite() && upper.is_finite() {
    let mid = (lower + upper) * 0.5
    let width = (upper - lower) * 0.5
    mid + @math.tanh(x) * width
  } else if lower.is_finite() {
    lower + x * x
  } else if upper.is_finite() {
    upper - x * x
  } else {
    x
  }
}
