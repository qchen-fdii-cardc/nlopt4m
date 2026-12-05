///|
priv struct QuadraticModel {
  h : Array[Array[Double]]
  c : Array[Double]
  eq : Array[Array[Double]]
  eq_rhs : Array[Double]
  ineq : Array[Array[Double]]
  ineq_rhs : Array[Double]
}

///|
fn qp_gradient(model : QuadraticModel, x : ArrayView[Double]) -> Array[Double] {
  model.c.mapi((i, coefficient) => {
    let mut result = coefficient
    for j in 0..<x.length() {
      result += (0.5 * model.h[i][j] + 0.5 * model.h[j][i]) * x[j]
    }
    result
  })
}

///|
fn qp_violation(model : QuadraticModel, x : ArrayView[Double]) -> Double {
  let mut result = 0.0
  for i in 0..<model.eq.length() {
    result = result.max((dot(model.eq[i][:], x) - model.eq_rhs[i]).abs())
  }
  for i in 0..<model.ineq.length() {
    result = result.max((model.ineq_rhs[i] - dot(model.ineq[i][:], x)).max(0.0))
  }
  result
}

///|
fn qp_report(
  model : QuadraticModel,
  x : Array[Double],
  eq_multipliers : Array[Double],
  ineq_multipliers : Array[Double],
  iterations : Int32,
  evaluations : Int32,
  termination : Termination,
) -> QuadraticSolution raise OptimizeError {
  let gradient = qp_gradient(model, x[:])
  let value = 0.5 * (dot(x[:], gradient[:]) + dot(model.c[:], x[:]))
  for i in 0..<model.eq.length() {
    for j in 0..<x.length() {
      gradient[j] -= model.eq[i][j] * eq_multipliers[i]
    }
  }
  for i in 0..<model.ineq.length() {
    for j in 0..<x.length() {
      gradient[j] -= model.ineq[i][j] * ineq_multipliers[i]
    }
  }
  let stationarity = gradient_norm(gradient[:])
  let violation = qp_violation(model, x[:])
  if !stationarity.is_finite() || !violation.is_finite() || !value.is_finite() {
    raise OptimizeError::NumericalFailure("quadratic report overflow")
  }
  {
    solution: {
      x,
      value,
      gradient_norm: stationarity,
      iterations,
      evaluations,
      termination,
    },
    equality_multipliers: eq_multipliers,
    inequality_multipliers: ineq_multipliers,
    constraint_violation: violation,
  }
}

///|
fn qp_independent(
  rows : Array[Array[Double]],
  candidate : ArrayView[Double],
) -> Bool raise OptimizeError {
  let basis : Array[Array[Double]] = []
  for row in rows {
    let v = row.copy()
    let original = gradient_norm(v[:])
    for q in basis {
      let factor = dot(q[:], v[:])
      for i in 0..<v.length() {
        v[i] -= factor * q[i]
      }
    }
    let length = gradient_norm(v[:])
    if !original.is_finite() || !length.is_finite() {
      raise OptimizeError::NumericalFailure("constraint independence overflow")
    }
    if original > 0.0 && length > 1.0e-10 * original {
      basis.push(v.map(value => value / length))
    }
  }
  let v = candidate.to_owned()
  let original = gradient_norm(v[:])
  for q in basis {
    let factor = dot(q[:], v[:])
    for i in 0..<v.length() {
      v[i] -= factor * q[i]
    }
  }
  let length = gradient_norm(v[:])
  if !original.is_finite() || !length.is_finite() {
    raise OptimizeError::NumericalFailure("constraint independence overflow")
  }
  original > 0.0 && length > 1.0e-10 * original
}

///|
fn qp_working_rows(
  model : QuadraticModel,
  active : Array[Int32],
) -> Array[Array[Double]] {
  let rows = model.eq.copy()
  for i in active {
    rows.push(model.ineq[i])
  }
  rows
}

///|
fn qp_active_set(
  model : QuadraticModel,
  start : Array[Double],
  tolerance : Double,
  max_iterations : Int32,
  max_evaluations : Int32,
  evaluations : Ref[Int32],
) -> QuadraticSolution raise OptimizeError {
  let mut x = start
  let active : Array[Int32] = []
  for i in 0..<model.ineq.length() {
    let slack = dot(model.ineq[i][:], x[:]) - model.ineq_rhs[i]
    if slack.abs() <= tolerance &&
      qp_independent(qp_working_rows(model, active), model.ineq[i][:]) {
      active.push(i)
    }
  }
  let mut eq_multipliers = Array::make(model.eq.length(), 0.0)
  let mut ineq_multipliers = Array::make(model.ineq.length(), 0.0)
  for iteration in 0..<=max_iterations {
    if evaluations.val >= max_evaluations {
      return qp_report(
        model,
        x,
        eq_multipliers,
        ineq_multipliers,
        iteration,
        evaluations.val,
        MaxEvaluations,
      )
    }
    evaluations.val += 1
    let gradient = qp_gradient(model, x[:])
    if gradient.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure("quadratic gradient overflow")
    }
    let working = qp_working_rows(model, active)
    let rhs = model.eq.mapi((i, row) => model.eq_rhs[i] - dot(row[:], x[:]))
    for i in active {
      rhs.push(model.ineq_rhs[i] - dot(model.ineq[i][:], x[:]))
    }
    let subproblem = equality_constrained_quadratic(
      model.h[:],
      gradient[:],
      working[:],
      rhs[:],
    )
    let multipliers = subproblem.equality_multipliers
    eq_multipliers = multipliers[:model.eq.length()].to_owned()
    ineq_multipliers = Array::make(model.ineq.length(), 0.0)
    let mut worst = -1
    for j in 0..<active.length() {
      let lambda = multipliers[model.eq.length() + j]
      ineq_multipliers[active[j]] = lambda
      if lambda < -tolerance &&
        (worst < 0 || lambda < multipliers[model.eq.length() + worst]) {
        worst = j
      }
    }
    let report = qp_report(
      model,
      x,
      eq_multipliers,
      ineq_multipliers,
      iteration,
      evaluations.val,
      MaxIterations,
    )
    if report.solution.gradient_norm <= tolerance &&
      worst < 0 &&
      report.constraint_violation <= tolerance {
      return qp_report(
        model,
        x,
        eq_multipliers,
        ineq_multipliers,
        iteration,
        evaluations.val,
        KktTolerance,
      )
    }
    if iteration == max_iterations {
      return report
    }
    if evaluations.val >= max_evaluations {
      return qp_report(
        model,
        x,
        eq_multipliers,
        ineq_multipliers,
        iteration,
        evaluations.val,
        MaxEvaluations,
      )
    }
    if report.solution.gradient_norm <= tolerance && worst >= 0 {
      ignore(active.remove(worst))
      continue
    }
    let step = subproblem.solution.x
    let mut alpha = 1.0
    let mut blocking = -1
    for i in 0..<model.ineq.length() {
      if !active.contains(i) {
        let directional = dot(model.ineq[i][:], step[:])
        if directional < 0.0 {
          let slack = dot(model.ineq[i][:], x[:]) - model.ineq_rhs[i]
          let candidate = (slack / -directional).max(0.0)
          if candidate < alpha && qp_independent(working, model.ineq[i][:]) {
            alpha = candidate
            blocking = i
          }
        }
      }
    }
    let next = x.mapi((i, value) => value + alpha * step[i])
    if next.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure("quadratic step overflow")
    }
    if next == x && blocking < 0 {
      raise OptimizeError::NumericalFailure("quadratic active set stagnated")
    }
    x = next
    if blocking >= 0 {
      active.push(blocking)
    }
  }
  abort("unreachable")
}

///|
/// Solve a dense convex quadratic program with equalities `Ae x = be` and
/// inequalities `Ai x >= bi`. The initial point may be infeasible; a phase-I
/// active-set problem searches for feasibility. Multipliers use
/// `L = f - mu'(Ae x - be) - lambda'(Ai x - bi)`.
///
/// The two phases each have an iteration allowance and share the evaluation
/// budget. This is not a general unboundedness-certifying linear-programming
/// solver; singular, inconsistent, or stalled subproblems raise errors.
///
/// ```mbt check
/// test {
///   let result = @constrained.quadratic_minimize(
///     [[1.0]],
///     [-2.0],
///     [],
///     [],
///     [[1.0], [-1.0]],
///     [1.0, -1.5],
///     [-3.0],
///   )
///   assert_true(result.solution.termination is KktTolerance)
///   assert_true((result.solution.x[0] - 1.5).abs() < 1.0e-6)
/// }
/// ```
pub fn quadratic_minimize(
  hessian : ArrayView[Array[Double]],
  linear : ArrayView[Double],
  equalities : ArrayView[Array[Double]],
  equality_rhs : ArrayView[Double],
  inequalities : ArrayView[Array[Double]],
  inequality_rhs : ArrayView[Double],
  initial : ArrayView[Double],
  tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 1000,
  max_evaluations~ : Int32 = 10000,
) -> QuadraticSolution raise OptimizeError {
  quadratic_minimize_inner(
    hessian,
    linear,
    equalities,
    equality_rhs,
    inequalities,
    inequality_rhs,
    initial,
    Ref(1),
    tolerance~,
    max_iterations~,
    max_evaluations~,
  ) catch {
    QpInfeasible::Equality =>
      raise OptimizeError::InvalidInput(
        "quadratic equality constraints are infeasible",
      )
    QpInfeasible::Inequality =>
      raise OptimizeError::InvalidInput("quadratic inequalities are infeasible")
    OptimizeError::_ as error => raise error
    error =>
      raise OptimizeError::NumericalFailure("quadratic solve failed: \{error}")
  }
}

///|
priv suberror QpInfeasible {
  Equality
  Inequality
}

///|
fn quadratic_minimize_inner(
  hessian : ArrayView[Array[Double]],
  linear : ArrayView[Double],
  equalities : ArrayView[Array[Double]],
  equality_rhs : ArrayView[Double],
  inequalities : ArrayView[Array[Double]],
  inequality_rhs : ArrayView[Double],
  initial : ArrayView[Double],
  evaluations : Ref[Int32],
  tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 1000,
  max_evaluations~ : Int32 = 10000,
) -> QuadraticSolution raise {
  validate_quadratic(hessian, linear, equalities, equality_rhs)
  let n = linear.length()
  if initial.length() != n ||
    initial.any(value => !value.is_finite()) ||
    inequalities.length() != inequality_rhs.length() ||
    inequality_rhs.any(value => !value.is_finite()) ||
    !tolerance.is_finite() ||
    tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 {
    raise OptimizeError::InvalidInput(
      "invalid quadratic constraints or options",
    )
  }
  for row in inequalities {
    if row.length() != n || row.any(value => !value.is_finite()) {
      raise OptimizeError::InvalidInput(
        "inequality rows must be finite and match x",
      )
    }
  }
  let model : QuadraticModel = {
    h: hessian.map(row => row.copy()),
    c: linear.to_owned(),
    eq: equalities.map(row => row.copy()),
    eq_rhs: equality_rhs.to_owned(),
    ineq: inequalities.map(row => row.copy()),
    ineq_rhs: inequality_rhs.to_owned(),
  }
  let initial_report = qp_report(
    model,
    initial.to_owned(),
    Array::make(model.eq.length(), 0.0),
    Array::make(model.ineq.length(), 0.0),
    0,
    evaluations.val,
    MaxIterations,
  )
  if initial_report.constraint_violation <= tolerance &&
    initial_report.solution.gradient_norm <= tolerance {
    return qp_report(
      model,
      initial.to_owned(),
      initial_report.equality_multipliers,
      initial_report.inequality_multipliers,
      0,
      evaluations.val,
      KktTolerance,
    )
  }
  if max_iterations == 0 || max_evaluations == 1 {
    return qp_report(
      model,
      initial.to_owned(),
      initial_report.equality_multipliers,
      initial_report.inequality_multipliers,
      0,
      evaluations.val,
      if max_iterations == 0 {
        MaxIterations
      } else {
        MaxEvaluations
      },
    )
  }
  let mut start = initial.to_owned()
  if !model.eq.is_empty() {
    let residual = model.eq.mapi((i, row) => {
      model.eq_rhs[i] - dot(row[:], start[:])
    })
    let correction = @linalg.pseudoinverse_solve(model.eq[:], residual[:]) catch {
      error =>
        raise OptimizeError::NumericalFailure(
          "equality feasibility solve failed: \{Repr(error)}",
        )
    }
    start = start.mapi((i, value) => value + correction[i])
    if start.any(value => !value.is_finite()) {
      raise OptimizeError::NumericalFailure(
        "equality feasibility correction overflow",
      )
    }
    for i in 0..<model.eq.length() {
      if (dot(model.eq[i][:], start[:]) - model.eq_rhs[i]).abs() > tolerance {
        raise QpInfeasible::Equality
      }
    }
  }
  if qp_violation(model, start[:]) > tolerance {
    if n == 2147483647 || model.ineq.length() == 2147483647 {
      raise OptimizeError::InvalidInput("phase-I dimensions overflow")
    }
    let phase_h = [
      for i in 0..<=n => {
        [
          for j in 0..<=n => if i == n && j == n { 1.0 } else { 0.0 }
        ]
      }
    ]
    let phase_c = [ for i in 0..<=n => if i == n { 1.0 } else { 0.0 } ]
    let phase_eq = model.eq.map(row => {
      let copy = row.copy()
      copy.push(0.0)
      copy
    })
    let phase_ineq = model.ineq.map(row => {
      let copy = row.copy()
      copy.push(1.0)
      copy
    })
    phase_ineq.push([ for i in 0..<=n => if i == n { 1.0 } else { 0.0 } ])
    let phase_rhs = model.ineq_rhs.copy()
    phase_rhs.push(0.0)
    let phase_model : QuadraticModel = {
      h: phase_h,
      c: phase_c,
      eq: phase_eq,
      eq_rhs: model.eq_rhs,
      ineq: phase_ineq,
      ineq_rhs: phase_rhs,
    }
    let phase_start = start.copy()
    let slack = qp_violation(model, start[:]) + 1.0
    if !slack.is_finite() {
      raise OptimizeError::NumericalFailure("phase-I slack overflow")
    }
    phase_start.push(slack)
    let phase = qp_active_set(
      phase_model, phase_start, tolerance, max_iterations, max_evaluations, evaluations,
    )
    if phase.solution.termination is MaxEvaluations {
      return qp_report(
        model,
        initial.to_owned(),
        initial_report.equality_multipliers,
        initial_report.inequality_multipliers,
        0,
        evaluations.val,
        MaxEvaluations,
      )
    }
    if !(phase.solution.termination is KktTolerance) {
      raise OptimizeError::NumericalFailure(
        "quadratic phase I did not converge",
      )
    }
    if phase.solution.x[n] > tolerance {
      raise QpInfeasible::Inequality
    }
    start = phase.solution.x[:n].to_owned()
    if qp_violation(model, start[:]) > tolerance {
      raise OptimizeError::NumericalFailure(
        "quadratic phase I produced an infeasible point",
      )
    }
  }
  qp_active_set(
    model, start, tolerance, max_iterations, max_evaluations, evaluations,
  )
}
