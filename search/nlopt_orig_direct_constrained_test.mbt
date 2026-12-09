///|
test "original DIRECT constrained facade matches C and short circuits" {
  for locally_biased in [false, true] {
    let first = Ref(0)
    let second = Ref(0)
    let objective : (ArrayView[Double]) -> Double raise = x => {
      (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7) - 2.0
    }
    let constraints : Array[(ArrayView[Double]) -> Double raise] = [
      x => {
        first.val += 1
        x[0] - 0.5
      },
      x => {
        second.val += 1
        1.0 - x[1]
      },
    ]
    let result = if locally_biased {
      @nlopt4m.nlopt_gn_orig_direct_l_constrained(
        objective,
        constraints,
        [-1.0, 0.0],
        [1.0, 2.0],
        max_evaluations=50,
      )
    } else {
      @nlopt4m.nlopt_gn_orig_direct_constrained(
        objective,
        constraints,
        [-1.0, 0.0],
        [1.0, 2.0],
        max_evaluations=50,
      )
    }
    assert_true(result.feasible && result.feasibility_known)
    assert_true(result.termination is EvaluationLimit)
    assert_eq(result.evaluations, if locally_biased { 51 } else { 75 })
    assert_eq(first.val, result.evaluations)
    assert_eq(second.val, if locally_biased { 27 } else { 26 })
    assert_true(
      (result.x[0] -
      (if locally_biased { 0.55967078189300401 } else { 0.51851851851851816 })).abs() <
      1.0e-12,
    )
    assert_true(
      (result.x[1] -
      (if locally_biased { 0.70370370370370372 } else { 0.77777777777777779 })).abs() <
      1.0e-12,
    )
    assert_true(result.value is Some(_))
  }
}

///|
test "original DIRECT extends budget until feasible" {
  for locally_biased in [false, true] {
    let objective : (ArrayView[Double]) -> Double raise = x => x[0] * x[0]
    let constraints : Array[(ArrayView[Double]) -> Double raise] = [
      x => x[0] - 0.95,
    ]
    let result = if locally_biased {
      @nlopt4m.nlopt_gn_orig_direct_l_constrained(
        objective,
        constraints,
        [-1.0],
        [1.0],
        max_evaluations=1,
      )
    } else {
      @nlopt4m.nlopt_gn_orig_direct_constrained(
        objective,
        constraints,
        [-1.0],
        [1.0],
        max_evaluations=1,
      )
    }
    assert_eq(result.evaluations, 15)
    assert_true(result.termination is EvaluationLimit)
    assert_true(result.feasible)
    assert_true((result.x[0] - 0.9629629629629628).abs() < 1.0e-12)
    let fixed_axis_constraints : Array[(ArrayView[Double]) -> Double raise] = [
      x => if x[1] == 0.25 { x[0] - 0.95 } else { -1.0 },
    ]
    let mixed = if locally_biased {
      @nlopt4m.nlopt_gn_orig_direct_l_constrained(
        objective,
        fixed_axis_constraints,
        [-1.0, 0.25],
        [1.0, 0.25],
        max_evaluations=1,
      )
    } else {
      @nlopt4m.nlopt_gn_orig_direct_constrained(
        objective,
        fixed_axis_constraints,
        [-1.0, 0.25],
        [1.0, 0.25],
        max_evaluations=1,
      )
    }
    assert_eq(mixed.evaluations, 15)
    assert_eq(mixed.x[1], 0.25)
    assert_true(mixed.feasible)
    assert_true((mixed.x[0] - result.x[0]).abs() < 1.0e-12)
  }
}

///|
test "original DIRECT constrained no feasible and fixed domain" {
  let constraints : Array[(ArrayView[Double]) -> Double raise] = [_ => -1.0]
  let result = @nlopt4m.nlopt_gn_orig_direct_l_constrained(
    x => x[0] * x[0],
    constraints,
    [-1.0],
    [1.0],
    max_evaluations=1,
    max_iterations=3,
  )
  assert_false(result.feasible)
  assert_true(result.feasibility_known && result.value is None)
  assert_true(result.termination is IterationLimit)
  assert_eq(result.evaluations, 9)
  let calls = Ref(0)
  let fixed_constraints : Array[(ArrayView[Double]) -> Double raise] = [
    _ => {
      calls.val += 1
      -1.0
    },
  ]
  let fixed = @nlopt4m.nlopt_gn_orig_direct_constrained(
    x => x[0] * x[0],
    fixed_constraints,
    [0.5],
    [0.5],
  )
  assert_true(fixed.termination is FixedDomain)
  assert_false(fixed.feasibility_known)
  assert_true(fixed.value is Some(0.25))
  assert_eq(fixed.evaluations, 1)
  assert_eq(calls.val, 0)
}

///|
test "original DIRECT hidden constraints and invalid constraint values" {
  let calls = Ref(0)
  let constraints : Array[(ArrayView[Double]) -> Double raise] = [
    _ => {
      calls.val += 1
      1.0
    },
  ]
  let result = @nlopt4m.nlopt_gn_orig_direct_constrained(
    x => if x[0] < 0.5 { 1.0 / 0.0 } else { x[0] * x[0] },
    constraints,
    [-1.0],
    [1.0],
    max_evaluations=1,
  )
  assert_true(result.feasible)
  assert_true(calls.val < result.evaluations)
  try
    @nlopt4m.nlopt_gn_orig_direct_constrained(
      x => x[0] * x[0],
      [_ => 0.0 / 0.0],
      [-1.0],
      [1.0],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected invalid constraint failure")
  }
}
