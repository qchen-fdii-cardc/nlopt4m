///|
test "NLopt AUGLAG_EQ matches equality-only C reference" {
  for
    solver in [
      @search.NloptAuglagLocal::NelderMead,
      @search.NloptAuglagLocal::Subplex,
    ] {
    let trace : Array[Array[Double]] = []
    let result = @search.nlopt_auglag_eq(
      x => {
        trace.push(x.to_owned())
        {
          value: (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 0.25) * (x[1] - 0.25),
          equalities: [x[1] - 0.25],
          inequalities: [],
        }
      },
      [0.8, 1.8],
      [-2.0, -2.0],
      [2.0, 2.0],
      equality_count=1,
      inequality_count=0,
      local_solver=solver,
      constraint_tolerance=1.0e-8,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      max_evaluations=80,
    )
    let (x, y, value) = if solver is Subplex {
      (0.99992771148681614, 0.25384429693222171, 0.00001478384453222761)
    } else {
      (1.0054058074951171, 0.26886856555938843, 0.00038524552094320333)
    }
    assert_eq(result.evaluations, 81)
    assert_eq(trace.length(), 81)
    assert_true(result.termination is EvaluationLimit)
    assert_true((result.x[0] - x).abs() < 1.0e-12)
    assert_true((result.x[1] - y).abs() < 1.0e-12)
    assert_true((result.value - value).abs() < 1.0e-12)
  }
}

///|
test "NLopt AUGLAG_EQ rejects unsupported subsidiary inequalities" {
  let calls = Ref(0)
  for
    solver in [
      @search.NloptAuglagLocal::NelderMead,
      @search.NloptAuglagLocal::Subplex,
      @search.NloptAuglagLocal::Cobyla,
    ] {
    try
      @search.nlopt_ln_auglag_eq(
        x => {
          calls.val += 1
          { value: x[0], equalities: [], inequalities: [x[0]], }
        },
        [0.0],
        [-1.0],
        [1.0],
        equality_count=0,
        inequality_count=1,
        local_solver=solver,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      )
    catch {
      @common.OptimizeError::InvalidInput(_) => ()
      error => fail("unexpected error: \{error}")
    } noraise {
      _ => fail("expected unsupported-constraint error")
    }
  }
  assert_eq(calls.val, 0)
}
