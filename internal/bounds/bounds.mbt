///|
pub fn validate_box(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> (Array[Double], Array[Double], Array[Double]) raise @common.OptimizeError {
  let n = initial.length()
  if n == 0 || lower.length() != n || upper.length() != n {
    raise @common.OptimizeError::InvalidInput(
      "box dimensions must match a nonempty initial point",
    )
  }
  let lo = lower.to_owned()
  let hi = upper.to_owned()
  let widths : Array[Double] = []
  for i in 0..<n {
    if !lo[i].is_finite() ||
      !hi[i].is_finite() ||
      lo[i] > hi[i] ||
      !initial[i].is_finite() ||
      initial[i] < lo[i] ||
      initial[i] > hi[i] {
      raise @common.OptimizeError::InvalidInput(
        "initial point and finite ordered bounds must be feasible",
      )
    }
    let width = hi[i] - lo[i]
    if !width.is_finite() {
      raise @common.OptimizeError::InvalidInput("box width must be finite")
    }
    widths.push(width)
  }
  (lo, hi, widths)
}
