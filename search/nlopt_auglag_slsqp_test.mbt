///|
test "gradient AUGLAG and AUGLAG_EQ follow pinned SLSQP budgets" {
  for eq_only in [false, true] {
    let budgets = [1, 2, 5, 10, 20, 80]
    let calls = if eq_only {
      [10, 3, 6, 10, 21, 81]
    } else {
      [18, 3, 6, 11, 21, 81]
    }
    let points = if eq_only {
      [
        (1.0000000000000004, 1.2589018065802791e-7),
        (0.0, 0.0),
        (0.99999999999999989, 2.5e-7),
        (1.0000000000000004, 1.2589018065802791e-7),
        (0.99999999999999922, 1.499992311461234e-6),
        (0.99999999999999878, 0.22369121901891947),
      ]
    } else {
      [
        (4.9999975002575459e-7, 1.2499993750643865e-7),
        (0.0, 0.0),
        (4.9999975002575459e-7, 1.2499993750643865e-7),
        (4.9999975002575459e-7, 1.2499993750643865e-7),
        (4.9999975002575459e-7, 1.2499993750643865e-7),
        (0.0055280789151609996, 0.0013820197287902499),
      ]
    }
    for index in 0..<budgets.length() {
      let trace : Array[Array[Double]] = []
      let result = @search.nlopt_auglag_slsqp(
        x => {
          trace.push(x.to_owned())
          {
            value: x[0] * x[0] + x[1] * x[1],
            gradient: [2.0 * x[0], 2.0 * x[1]],
            constraints: {
              equalities: [x[1] - 0.25],
              inequalities: [x[0] - 1.0],
              equality_jacobian: [[0.0, 1.0]],
              inequality_jacobian: [[1.0, 0.0]],
            },
          }
        },
        [0.0, 0.0],
        [-2.0, -2.0],
        [2.0, 2.0],
        equality_count=1,
        inequality_count=1,
        constraint_tolerance=1.0e-8,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        pass_inequalities_to_local=eq_only,
        max_evaluations=budgets[index],
      )
      let (x, y) = points[index]
      assert_true(result.termination is EvaluationLimit)
      assert_eq(result.evaluations, calls[index])
      assert_eq(trace.length(), calls[index])
      assert_true((result.x[0] - x).abs() < 1.0e-11)
      assert_true((result.x[1] - y).abs() < 1.0e-11)
      assert_true((result.value - (x * x + y * y)).abs() < 1.0e-11)
      assert_false(result.feasible)
      assert_eq(trace[0], [0.0, 0.0])
      assert_eq(trace[1], [0.0, 0.0])
      if budgets[index] != 2 {
        let expected_first_step = if eq_only { 1.0 } else { 1.0e-6 }
        assert_true((trace[2][0] - expected_first_step).abs() < 1.0e-12)
        assert_true((trace[2][1] - 2.5e-7).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "AUGLAG_EQ passes an impossible inequality to SLSQP" {
  let result = @search.nlopt_auglag_slsqp(
    x => {
      value: x[0] * x[0] + x[1] * x[1],
      gradient: [2.0 * x[0], 2.0 * x[1]],
      constraints: {
        equalities: [x[1] - 0.25],
        inequalities: [-1.0],
        equality_jacobian: [[0.0, 1.0]],
        inequality_jacobian: [[0.0, 0.0]],
      },
    },
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    equality_count=1,
    inequality_count=1,
    constraint_tolerance=1.0e-8,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    pass_inequalities_to_local=true,
    max_evaluations=80,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 81)
  assert_eq(result.x[0], 0.0)
  assert_true((result.x[1] - 1.25e-7).abs() < 1.0e-12)
  assert_false(result.feasible)
}

///|
test "AUGLAG_EQ outer feasibility excludes passed inequalities" {
  let result = @search.nlopt_auglag_slsqp(
    x => {
      value: (x[0] - 1.0) * (x[0] - 1.0),
      gradient: [2.0 * (x[0] - 1.0)],
      constraints: {
        equalities: [0.0],
        inequalities: [-1.0],
        equality_jacobian: [[0.0]],
        inequality_jacobian: [[0.0]],
      },
    },
    [0.0],
    [-2.0],
    [2.0],
    equality_count=1,
    inequality_count=1,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    pass_inequalities_to_local=true,
    max_evaluations=80,
  )
  assert_true(result.feasible)
  assert_eq(result.penalty, 0.0)
}

///|
test "gradient AUGLAG validates callback derivative dimensions" {
  try
    @search.nlopt_auglag_slsqp(
      _ => {
        value: 0.0,
        gradient: [],
        constraints: {
          equalities: [0.0],
          inequalities: [],
          equality_jacobian: [[1.0]],
          inequality_jacobian: [],
        },
      },
      [0.0],
      [-1.0],
      [1.0],
      equality_count=1,
      inequality_count=0,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    )
  catch {
    @common.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid gradient")
  }
}

///|
test "gradient AUGLAG propagates SLSQP failure without inventing a best point" {
  let result = @nlopt4m.nlopt_auglag_slsqp(
    x => {
      value: x[0] * x[0] + x[1] * x[1],
      gradient: [2.0 * x[0], 2.0 * x[1]],
      constraints: {
        equalities: [],
        inequalities: [],
        equality_jacobian: [],
        inequality_jacobian: [],
      },
    },
    [2.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    equality_count=0,
    inequality_count=0,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=80,
  )
  assert_true(result.termination is LocalFailure(RoundoffLimited))
  assert_eq(result.x, [2.0, 0.0])
  assert_true(result.value.is_inf())
  assert_true(result.penalty.is_inf())
  assert_false(result.feasible)
  assert_eq(result.evaluations, 4)
}
