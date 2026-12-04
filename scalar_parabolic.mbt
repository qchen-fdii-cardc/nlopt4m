///|
fn scalar_parabolic(
  objective : (Double) -> Double raise,
  lower : Double,
  upper : Double,
  absolute_tolerance : Double,
  relative_tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
) -> ScalarSolution raise {
  let mut a = lower
  let mut b = upper
  let mut best_x = lower
  let mut best_value = scalar_value(objective, lower)
  let mut evaluations = 1
  let mut iterations = 0
  if evaluations >= max_evaluations {
    return scalar_result(
      best_x,
      best_value,
      a,
      b,
      iterations,
      evaluations,
      MaxEvaluations,
    )
  }
  let upper_value = scalar_value(objective, upper)
  evaluations += 1
  if upper_value < best_value {
    best_x = upper
    best_value = upper_value
  }
  let tolerance = absolute_tolerance + relative_tolerance * a.abs().max(b.abs())
  if !tolerance.is_finite() {
    raise OptimizeError::NumericalFailure("scalar tolerance overflow")
  }
  if b - a <= tolerance {
    return scalar_result(
      best_x,
      best_value,
      a,
      b,
      iterations,
      evaluations,
      IntervalTolerance,
    )
  }
  if iterations >= max_iterations {
    return scalar_result(
      best_x,
      best_value,
      a,
      b,
      iterations,
      evaluations,
      MaxIterations,
    )
  }
  if evaluations >= max_evaluations {
    return scalar_result(
      best_x,
      best_value,
      a,
      b,
      iterations,
      evaluations,
      MaxEvaluations,
    )
  }
  let fraction = 0.3819660112501051
  let mut x = a + fraction * (b - a)
  if x <= a || x >= b {
    return scalar_result(
      best_x,
      best_value,
      a,
      b,
      iterations,
      evaluations,
      Stagnated,
    )
  }
  let mut fx = scalar_value(objective, x)
  evaluations += 1
  if fx < best_value {
    best_x = x
    best_value = fx
  }
  let mut w = x
  let mut v = x
  let mut fw = fx
  let mut fv = fx
  let mut d = 0.0
  let mut e = 0.0
  for ;; {
    let interval_tolerance = absolute_tolerance +
      relative_tolerance * a.abs().max(b.abs())
    if !interval_tolerance.is_finite() {
      raise OptimizeError::NumericalFailure("scalar tolerance overflow")
    }
    if b - a <= interval_tolerance {
      return scalar_result(
        best_x,
        best_value,
        a,
        b,
        iterations,
        evaluations,
        IntervalTolerance,
      )
    }
    if iterations >= max_iterations {
      return scalar_result(
        best_x,
        best_value,
        a,
        b,
        iterations,
        evaluations,
        MaxIterations,
      )
    }
    if evaluations >= max_evaluations {
      return scalar_result(
        best_x,
        best_value,
        a,
        b,
        iterations,
        evaluations,
        MaxEvaluations,
      )
    }
    let midpoint = a + 0.5 * (b - a)
    let step_tolerance = 0.5 *
      (absolute_tolerance + relative_tolerance * x.abs())
    let mut parabolic = false
    if e.abs() > step_tolerance {
      let r = (x - w) * (fx - fv)
      let q0 = (x - v) * (fx - fw)
      let mut p = (x - v) * q0 - (x - w) * r
      let mut q = 2.0 * (q0 - r)
      if q > 0.0 {
        p = -p
      } else {
        q = -q
      }
      let previous = e
      e = d
      if p.is_finite() &&
        q.is_finite() &&
        q > 0.0 &&
        p.abs() < (0.5 * q * previous).abs() &&
        p > q * (a - x) &&
        p < q * (b - x) {
        d = p / q
        let u = x + d
        if u - a < 2.0 * step_tolerance || b - u < 2.0 * step_tolerance {
          d = if midpoint >= x { step_tolerance } else { -step_tolerance }
        }
        parabolic = true
      }
    }
    if !parabolic {
      e = if x < midpoint { b - x } else { a - x }
      d = fraction * e
    }
    let delta = if d.abs() >= step_tolerance {
      d
    } else if d >= 0.0 {
      step_tolerance
    } else {
      -step_tolerance
    }
    let u = x + delta
    if !u.is_finite() || u <= a || u >= b || u == x {
      return scalar_result(
        best_x,
        best_value,
        a,
        b,
        iterations,
        evaluations,
        Stagnated,
      )
    }
    let fu = scalar_value(objective, u)
    evaluations += 1
    if fu < best_value {
      best_x = u
      best_value = fu
    }
    if fu <= fx {
      if u < x {
        b = x
      } else {
        a = x
      }
      v = w
      fv = fw
      w = x
      fw = fx
      x = u
      fx = fu
    } else {
      if u < x {
        a = u
      } else {
        b = u
      }
      if fu <= fw || w == x {
        v = w
        fv = fw
        w = u
        fw = fu
      } else if fu <= fv || v == x || v == w {
        v = u
        fv = fu
      }
    }
    iterations += 1
  }
}
