///|
test "NLopt AUGLAG matches constrained C reference traces and budget overshoot" {
  for
    (solver, budget) in [
      (@search.NloptAuglagLocal::NelderMead, 80),
      (Subplex, 80),
      (NelderMead, 1),
    ] {
    let trace : Array[Array[Double]] = []
    let result = @search.nlopt_auglag(
      x => {
        trace.push(x.to_owned())
        {
          value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
          equalities: [x[1] - 0.25],
          inequalities: [x[0] - 0.4],
        }
      },
      [0.8, 1.8],
      [-2.0, -2.0],
      [2.0, 2.0],
      equality_count=1,
      inequality_count=1,
      local_solver=solver,
      constraint_tolerance=1.0e-8,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      max_evaluations=budget,
    )
    let expected = if solver is Subplex {
      [
        (0, 0.8, 1.8),
        (33, 1.0054058074951171, 0.26886856555938843),
        (47, 0.99992771148681614, 0.25384429693222171),
        (55, 0.99992771148681614, 0.25384429693222171),
        (79, 1.0480234146118161, 0.26800445318222171),
        (80, 0.99992771148681614, 0.25384429693222171),
      ]
    } else if budget == 1 {
      [
        (0, 0.8, 1.8),
        (1, 0.8, 1.8),
        (20, 0.73124999999999973, 0.93867187500000071),
        (33, 1.0054058074951171, 0.26886856555938843),
        (34, 1.0054058074951171, 0.26886856555938843),
      ]
    } else {
      [
        (0, 0.8, 1.8),
        (1, 0.8, 1.8),
        (33, 1.0054058074951171, 0.26886856555938843),
        (34, 1.0054058074951171, 0.26886856555938843),
        (58, 0.99841142885634326, 0.22640335559845093),
        (79, 0.92178179018446826, 0.21730911731720093),
        (80, 0.99841142885634326, 0.22640335559845093),
      ]
    }
    let (x, y, value) = if solver is Subplex {
      (0.99992771148681614, 0.25384429693222171, 0.00001478384453222761)
    } else {
      (1.0054058074951171, 0.26886856555938843, 0.00038524552094320333)
    }
    assert_eq(result.evaluations, if budget == 1 { 35 } else { 81 })
    assert_eq(trace.length(), result.evaluations)
    assert_true(result.termination is EvaluationLimit)
    assert_true(!result.feasible)
    assert_true((result.x[0] - x).abs() < 1.0e-12)
    assert_true((result.x[1] - y).abs() < 1.0e-12)
    assert_true((result.value - value).abs() < 1.0e-12)
    for (index, expected_x, expected_y) in expected {
      if (trace[index][0] - expected_x).abs() >= 1.0e-12 ||
        (trace[index][1] - expected_y).abs() >= 1.0e-12 {
        fail("evaluation \{index}: \{Repr(trace[index])}")
      }
    }
  }
}

///|
test "NLopt AUGLAG validates constraint counts" {
  try
    @search.nlopt_auglag(
      x => { value: x[0], equalities: [], inequalities: [], },
      [0.0],
      [-1.0],
      [1.0],
      equality_count=1,
      inequality_count=0,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    )
  catch {
    @common.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected constraint-count error")
  }
  try
    @search.nlopt_auglag(
      x => { value: x[0], equalities: [], inequalities: [], },
      [0.0],
      [-1.0],
      [1.0],
      equality_count=0,
      inequality_count=0,
      local_step_tolerance={ absolute: 0.0, relative: 0.0, },
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected local-tolerance error")
  }
}

///|
test "NLopt AUGLAG matches C for active inequality and no constraints" {
  for constrained in [true, false] {
    let trace : Array[Array[Double]] = []
    let result = @search.nlopt_auglag(
      x => {
        trace.push(x.to_owned())
        {
          value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
          equalities: if constrained {
            [x[1] - 0.25]
          } else {
            []
          },
          inequalities: if constrained {
            [x[0] - 1.4]
          } else {
            []
          },
        }
      },
      [0.8, 1.8],
      [-2.0, -2.0],
      [2.0, 2.0],
      equality_count=if constrained { 1 } else { 0 },
      inequality_count=if constrained { 1 } else { 0 },
      constraint_tolerance=1.0e-8,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      max_evaluations=80,
    )
    let (x, y, value, count, index, checkpoint_x, checkpoint_y) = if constrained {
      (
        1.3623517193355692, 0.27006855010986441, 0.13170151520895526, 81, 46, 1.4152888745069501,
        0.26333942413330191,
      )
    } else {
      (
        1.0143516540527344, 0.25540895462036317, 0.00023522676413451638, 36, 32,
        1.0143516540527344, 0.25540895462036317,
      )
    }
    assert_eq(result.evaluations, count)
    assert_eq(trace.length(), count)
    if constrained {
      assert_true(result.termination is EvaluationLimit)
      assert_true(!result.feasible)
    } else {
      assert_true(result.termination is FunctionTolerance)
      assert_true(result.feasible)
      assert_eq(result.penalty, 0.0)
    }
    assert_true((result.x[0] - x).abs() < 1.0e-12)
    assert_true((result.x[1] - y).abs() < 1.0e-12)
    assert_true((result.value - value).abs() < 1.0e-12)
    assert_true((trace[index][0] - checkpoint_x).abs() < 1.0e-12)
    assert_true((trace[index][1] - checkpoint_y).abs() < 1.0e-12)
  }
}

///|
test "NLopt AUGLAG no-constraint target matches C stop priority" {
  let result = @search.nlopt_auglag(
    x => {
      value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
      equalities: [],
      inequalities: [],
    },
    [0.8, 1.8],
    [-2.0, -2.0],
    [2.0, 2.0],
    equality_count=0,
    inequality_count=0,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    target_value=3.0,
    max_evaluations=80,
  )
  assert_true(result.termination is StopValue)
  assert_eq(result.evaluations, 2)
  assert_eq(result.x, [0.8, 1.8])
  assert_true((result.value - 2.4425).abs() < 1.0e-12)
}

///|
test "NLopt AUGLAG follows C with a fixed coordinate" {
  let trace : Array[Array[Double]] = []
  let result = @search.nlopt_auglag(
    x => {
      trace.push(x.to_owned())
      {
        value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
        equalities: [x[1] - 0.25],
        inequalities: [x[0] - 0.4],
      }
    },
    [0.8, 1.8],
    [0.8, -2.0],
    [0.8, 2.0],
    equality_count=1,
    inequality_count=1,
    constraint_tolerance=1.0e-8,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=80,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 81)
  assert_eq(result.x[0], 0.8)
  assert_true((result.x[1] - 0.253125).abs() < 1.0e-12)
  assert_true((result.value - 0.040009765625).abs() < 1.0e-12)
  assert_eq(trace[10][0], 0.8)
  assert_true(trace[10][1].abs() < 1.0e-12)
}
