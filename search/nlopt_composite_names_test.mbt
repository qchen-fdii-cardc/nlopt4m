///|
test "NLopt GD MLSL names use the C MLSL core with explicit derivative-free local solvers" {
  for sobol in [false, true] {
    let trace : Array[Array[Double]] = []
    let objective : (ArrayView[Double]) -> Double raise = x => {
      trace.push(x.to_owned())
      (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
    }
    let result = if sobol {
      @search.nlopt_gd_mlsl_lds(
        objective,
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
    } else {
      @search.nlopt_gd_mlsl(
        objective,
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        seed=42UL,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
    }
    let (x, y, value) = if sobol {
      (0.19300079345703125, 0.6960906982421875, 0.000094836812932043375)
    } else {
      (0.18354659944312268, 0.7038782476909482, 0.00031583680534208735)
    }
    assert_eq(trace.length(), 80)
    assert_true(result.termination is EvaluationLimit)
    assert_true((result.x[0] - x).abs() < 1.0e-12)
    assert_true((result.x[1] - y).abs() < 1.0e-12)
    assert_true((result.value - value).abs() < 1.0e-12)
  }
}

///|
test "NLopt LD AUGLAG names use the C outer method with explicit derivative-free local solvers" {
  for equality_only in [false, true] {
    let objective : (ArrayView[Double]) -> @search.ValueConstraints raise = x => {
      value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
      equalities: [x[1] - 0.25],
      inequalities: if equality_only {
        []
      } else {
        [x[0] - 0.4]
      },
    }
    let result = if equality_only {
      @search.nlopt_ld_auglag_eq(
        objective,
        [0.8, 1.8],
        [-2.0, -2.0],
        [2.0, 2.0],
        equality_count=1,
        inequality_count=0,
        constraint_tolerance=1.0e-8,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
    } else {
      @search.nlopt_ld_auglag(
        objective,
        [0.8, 1.8],
        [-2.0, -2.0],
        [2.0, 2.0],
        equality_count=1,
        inequality_count=1,
        constraint_tolerance=1.0e-8,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
    }
    assert_eq(result.evaluations, 81)
    assert_true(result.termination is EvaluationLimit)
    assert_true((result.x[0] - 1.0054058074951171).abs() < 1.0e-12)
    assert_true((result.x[1] - 0.26886856555938843).abs() < 1.0e-12)
    assert_true((result.value - 0.00038524552094320333).abs() < 1.0e-12)
  }
}
