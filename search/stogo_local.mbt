// The MIT License (MIT)
//
// Copyright (c) 1998 by S. Zertchaninov and K. Madsen.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to
// the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
// LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
// OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
// WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

///|
// Adapted from NLopt 2.11.0 src/algs/stogo/local.cc. Bound handling,
// stopping and numerical safeguards differ from that implementation.
priv enum StogoLocalStatus {
  Stationary
  Outside
  Unfinished
}

///|
priv struct StogoLocalResult {
  x : Array[Double]
  value : Double
  status : StogoLocalStatus
  max_gradient : Double
}

///|
fn stogo_projected_gradient(
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> Array[Double] {
  gradient.mapi((i, g) => {
    if lower[i] == upper[i] ||
      (x[i] <= lower[i] && g > 0.0) ||
      (x[i] >= upper[i] && g < 0.0) {
      0.0
    } else {
      g
    }
  })
}

///|
fn stogo_dogleg(
  gradient : ArrayView[Double],
  hessian : Array[Array[Double]],
  inverse : Array[Array[Double]],
  radius : Double,
) -> Array[Double] raise OptimizeError {
  let newton = @linalg.matrix_vector(inverse, gradient).map(g => -g)
  let newton_norm = @linalg.gradient_norm(newton[:])
  let gradient_norm = @linalg.gradient_norm(gradient)
  if !newton_norm.is_finite() || !gradient_norm.is_finite() {
    raise OptimizeError::NumericalFailure("StoGO dogleg norm overflow")
  }
  if newton_norm <= radius {
    return newton
  }
  let bg = @linalg.matrix_vector(hessian, gradient)
  let curvature = @linalg.dot(gradient, bg[:])
  let squared = @linalg.dot(gradient, gradient)
  if !curvature.is_finite() || !squared.is_finite() || curvature <= 0.0 {
    raise OptimizeError::NumericalFailure("StoGO dogleg curvature is invalid")
  }
  let alpha = squared / curvature
  let cauchy = gradient.map(g => -alpha * g)
  let cauchy_norm = @linalg.gradient_norm(cauchy[:])
  if !alpha.is_finite() || !cauchy_norm.is_finite() {
    raise OptimizeError::NumericalFailure("StoGO Cauchy step overflow")
  }
  if cauchy_norm >= radius {
    return gradient.map(g => -radius * (g / gradient_norm))
  }
  // Solve the intersection using vectors scaled by the trust-region radius.
  let direction = newton.mapi((i, value) => (value - cauchy[i]) / radius)
  let scaled = cauchy.map(value => value / radius)
  let a = @linalg.dot(direction[:], direction[:])
  let b = @linalg.dot(scaled[:], direction[:])
  let c = 1.0 - @linalg.dot(scaled[:], scaled[:])
  let discriminant = b * b + a * c
  if !a.is_finite() ||
    !b.is_finite() ||
    !discriminant.is_finite() ||
    a <= 0.0 ||
    discriminant < 0.0 {
    raise OptimizeError::NumericalFailure("StoGO dogleg intersection failed")
  }
  let root = discriminant.sqrt()
  let fraction = if b > 0.0 { c / (b + root) } else { (root - b) / a }
  let step = cauchy.mapi((i, value) => value + fraction * (newton[i] - value))
  if !fraction.is_finite() || step.any(value => !value.is_finite()) {
    raise OptimizeError::NumericalFailure("StoGO dogleg step overflow")
  }
  step
}

///|
fn stogo_local_search(
  run : StogoRun,
  box : StogoBox,
  start : Array[Double],
) -> StogoLocalResult raise {
  let n = start.length()
  let mut x = start.copy()
  let (initial_value, initial_gradient, initial_norm) = run.evaluate(x[:])
  let mut value = initial_value
  let mut gradient = initial_gradient
  let mut max_gradient = initial_norm
  let mut shortest = 0.0
  let mut longest = 0.0
  let mut closest = 0.0
  for i in 0..<n {
    let width = box.upper[i] - box.lower[i]
    if width > 0.0 {
      if shortest == 0.0 || width < shortest {
        shortest = width
      }
      longest = longest.max(width)
      let distance = (x[i] - box.lower[i]).min(box.upper[i] - x[i])
      if closest == 0.0 || distance < closest {
        closest = distance
      }
    }
  }
  let mut radius = if closest > 0.0 { 0.5 * closest } else { shortest / 7.0 }
  let hessian = @linalg.identity_matrix(n)
  let inverse = @linalg.identity_matrix(n)
  let mut outside_steps = 0
  for _ in 0..<run.local_max_iterations {
    if run.stop() is Some(_) {
      return { x, value, status: Unfinished, max_gradient, }
    }
    let projected = stogo_projected_gradient(
      x[:],
      gradient[:],
      run.lower[:],
      run.upper[:],
    )
    let norm = @linalg.gradient_norm(projected[:])
    if !norm.is_finite() {
      raise OptimizeError::NumericalFailure("StoGO projected gradient overflow")
    }
    if norm <= run.gradient_tolerance {
      return {
        x,
        value,
        status: if stogo_inside(x[:], box) {
          Stationary
        } else {
          Outside
        },
        max_gradient,
      }
    }
    if radius <= 0.0 || !radius.is_finite() {
      return { x, value, status: Unfinished, max_gradient, }
    }
    let proposed = stogo_dogleg(projected[:], hessian, inverse, radius)
    let raw = x.mapi((i, current) => current + proposed[i])
    if raw.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure("StoGO trial point overflow")
    }
    let next = raw.mapi((i, point) => {
      point.clamp(min=run.lower[i], max=run.upper[i])
    })
    let step = next.mapi((i, point) => point - x[i])
    let step_norm = @linalg.gradient_norm(step[:])
    if !step_norm.is_finite() {
      raise OptimizeError::NumericalFailure("StoGO step norm overflow")
    }
    if step_norm == 0.0 {
      return { x, value, status: Unfinished, max_gradient, }
    }
    if stogo_inside(next[:], box) {
      outside_steps = 0
    } else {
      outside_steps += 1
      if outside_steps > 1 {
        return { x, value, status: Outside, max_gradient, }
      }
    }
    let bs = @linalg.matrix_vector(hessian, step[:])
    let predicted = -@linalg.dot(projected[:], step[:]) -
      0.5 * @linalg.dot(step[:], bs[:])
    if !predicted.is_finite() {
      raise OptimizeError::NumericalFailure("StoGO model reduction overflow")
    }
    if predicted <= 0.0 {
      return { x, value, status: Unfinished, max_gradient, }
    }
    let (next_value, next_gradient, next_norm) = run.evaluate(next[:])
    max_gradient = max_gradient.max(next_norm)
    let reduction = value - next_value
    let ratio = reduction / predicted
    if !reduction.is_finite() || !ratio.is_finite() {
      raise OptimizeError::NumericalFailure("StoGO reduction ratio overflow")
    }
    if ratio > 0.75 {
      radius = if radius >= 0.5 * longest { longest } else { 2.0 * radius }
    } else if ratio < 0.25 {
      radius /= 3.0
    }
    if ratio > 0.0 {
      let difference = next_gradient.mapi((i, g) => g - gradient[i])
      stogo_bfgs(hessian, inverse, step[:], difference[:])
      x = next
      value = next_value
      gradient = next_gradient
    }
  }
  { x, value, status: Unfinished, max_gradient, }
}

///|
fn stogo_bfgs(
  hessian : Array[Array[Double]],
  inverse : Array[Array[Double]],
  step : ArrayView[Double],
  difference : ArrayView[Double],
) -> Unit raise OptimizeError {
  let ys = @linalg.dot(step, difference)
  let step_norm = @linalg.gradient_norm(step)
  let difference_norm = @linalg.gradient_norm(difference)
  let scale = step_norm * difference_norm
  if !ys.is_finite() || !scale.is_finite() {
    raise OptimizeError::NumericalFailure("StoGO BFGS curvature overflow")
  }
  if ys <= 1.4901161193847656e-8 * scale || ys <= 0.0 {
    return
  }
  let bs = @linalg.matrix_vector(hessian, step)
  let hy = @linalg.matrix_vector(inverse, difference)
  let sbs = @linalg.dot(step, bs[:])
  let yhy = @linalg.dot(difference, hy[:])
  if !sbs.is_finite() || !yhy.is_finite() || sbs <= 0.0 {
    raise OptimizeError::NumericalFailure("StoGO BFGS model is invalid")
  }
  let coefficient = (1.0 + yhy / ys) / ys
  for i in 0..<step.length() {
    for j in 0..<step.length() {
      hessian[i][j] += difference[i] * difference[j] / ys - bs[i] * bs[j] / sbs
      inverse[i][j] += coefficient * step[i] * step[j] -
        (step[i] * hy[j] + hy[i] * step[j]) / ys
      if !hessian[i][j].is_finite() || !inverse[i][j].is_finite() {
        raise OptimizeError::NumericalFailure("StoGO BFGS update overflow")
      }
    }
  }
}
