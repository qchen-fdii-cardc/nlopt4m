///|
test "exact-Hessian equality methods converge on nonlinear constraints" {
  for
    algorithm in [
      @nlopt4m.EqualityNewtonMethod::NewtonLagrange,
      @nlopt4m.EqualityNewtonMethod::LagrangeSqp,
    ] {
    let result = @nlopt4m.equality_newton(
      x => {
        value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 1.0) * (x[1] - 1.0),
        gradient: [2.0 * (x[0] - 1.0), 2.0 * (x[1] - 1.0)],
        constraints: {
          equalities: [x[0] * x[0] + x[1] * x[1] - 1.0],
          inequalities: [],
          equality_jacobian: [[2.0 * x[0], 2.0 * x[1]]],
          inequality_jacobian: [],
        },
      },
      (_, mu) => {
        let diagonal = 2.0 - 2.0 * mu[0]
        [[diagonal, 0.0], [0.0, diagonal]]
      },
      [0.8, 0.6],
      algorithm~,
      gradient_tolerance=1.0e-9,
      feasibility_tolerance=1.0e-9,
    )
    assert_true(result.solution.termination is KktTolerance)
    assert_true((result.solution.x[0] - 1.0 / 2.0.sqrt()).abs() < 1.0e-8)
    assert_true((result.solution.x[1] - 1.0 / 2.0.sqrt()).abs() < 1.0e-8)
    assert_true(
      (result.equality_multipliers[0] - (1.0 - 2.0.sqrt())).abs() < 1.0e-8,
    )
  }
}

///|
test "exact-Hessian method handles indefinite Hessians and strict budgets" {
  let objective : (ArrayView[Double]) -> @nlopt4m.ConstrainedEvaluation raise = x => {
    value: x[0] * x[0] - x[1] * x[1],
    gradient: [2.0 * x[0], -2.0 * x[1]],
    constraints: {
      equalities: [x[1]],
      inequalities: [],
      equality_jacobian: [[0.0, 1.0]],
      inequality_jacobian: [],
    },
  }
  let hessian : (ArrayView[Double], ArrayView[Double]) -> Array[Array[Double]] raise = (
    _,
    _,
  ) => [[2.0, 0.0], [0.0, -2.0]]
  let result = @nlopt4m.equality_newton(objective, hessian, [2.0, 3.0])
  assert_true(result.solution.termination is KktTolerance)
  assert_true(result.solution.x.all(value => value.abs() < 1.0e-8))
  let limited = @nlopt4m.equality_newton(
    objective,
    hessian,
    [2.0, 3.0],
    max_evaluations=1,
  )
  assert_true(limited.solution.termination is MaxEvaluations)
  assert_eq(limited.solution.evaluations, 1)
  assert_eq(limited.solution.x, [2.0, 3.0])
}

///|
test "exact-Hessian method rejects inequalities and invalid Hessians" {
  let objective : (ArrayView[Double]) -> @nlopt4m.ConstrainedEvaluation raise = x => {
    value: x[0] * x[0],
    gradient: [2.0 * x[0]],
    constraints: {
      equalities: [],
      inequalities: [x[0]],
      equality_jacobian: [],
      inequality_jacobian: [[1.0]],
    },
  }

  try @nlopt4m.equality_newton(objective, (_, _) => [[2.0]], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected inequality rejection")
  }
  let unconstrained : (ArrayView[Double]) -> @nlopt4m.ConstrainedEvaluation raise = x => {
    ..objective(x),
    constraints: {
      equalities: [],
      inequalities: [],
      equality_jacobian: [],
      inequality_jacobian: [],
    },
  }
  try @nlopt4m.equality_newton(unconstrained, (_, _) => [], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected Hessian validation error")
  }
}

///|
test "equality Newton preserves its checkpoint after rejected budgeted trials" {
  let result = @nlopt4m.equality_newton(
    x => {
      value: 0.0,
      gradient: [0.0],
      constraints: {
        equalities: [x[0] * x[0] * x[0] - 1.0],
        inequalities: [],
        equality_jacobian: [[3.0 * x[0] * x[0]]],
        inequality_jacobian: [],
      },
    },
    (_, _) => [[0.0]],
    [0.1],
    max_evaluations=2,
  )
  assert_true(result.solution.termination is MaxEvaluations)
  assert_eq(result.solution.evaluations, 2)
  assert_eq(result.solution.x, [0.1])
}
