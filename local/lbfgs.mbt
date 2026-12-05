///|
priv struct LbfgsPair {
  s : Array[Double]
  y : Array[Double]
  rho : Double
}

///|
fn lbfgs_direction(
  gradient : ArrayView[Double],
  history : Array[LbfgsPair],
) -> Array[Double] {
  let q = gradient.to_owned()
  let alpha = Array::make(history.length(), 0.0)
  for index in 0..<history.length() {
    let i = history.length() - 1 - index
    let pair = history[i]
    alpha[i] = pair.rho * dot(pair.s[:], q[:])
    for j in 0..<q.length() {
      q[j] -= alpha[i] * pair.y[j]
    }
  }
  if !history.is_empty() {
    let last = history[history.length() - 1]
    let yy = dot(last.y[:], last.y[:])
    let scale = 1.0 / (last.rho * yy)
    if scale.is_finite() && scale > 0.0 {
      for j in 0..<q.length() {
        q[j] *= scale
      }
    }
  }
  for i in 0..<history.length() {
    let pair = history[i]
    let beta = pair.rho * dot(pair.y[:], q[:])
    for j in 0..<q.length() {
      q[j] += pair.s[j] * (alpha[i] - beta)
    }
  }
  q.map(value => -value)
}

///|
fn lbfgs_remember(
  history : Array[LbfgsPair],
  limit : Int32,
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  next_x : ArrayView[Double],
  next_gradient : ArrayView[Double],
) -> Unit {
  let s = x.mapi((i, value) => next_x[i] - value)
  let y = gradient.mapi((i, value) => next_gradient[i] - value)
  let ys = dot(y[:], s[:])
  let scale = gradient_norm(y[:]) * gradient_norm(s[:])
  let rho = 1.0 / ys
  if !ys.is_finite() ||
    !scale.is_finite() ||
    !rho.is_finite() ||
    ys <= 1.0e-10 * scale ||
    ys <= 0.0 {
    return
  }
  if history.length() == limit {
    ignore(history.remove(0))
  }
  history.push({ s, y, rho, })
}
