///|
test "NLopt facade exposes search and constrained solver families" {
  let direct = @nlopt.nlopt_gn_direct(
    x => x[0] * x[0],
    [-1.0],
    [1.0],
    max_evaluations=10,
  )
  let direct_result : @nlopt.NloptDirectSolution = direct
  assert_true(direct_result.value <= 1.0e-12)
  let solution = @nlopt.nlopt_ln_cobyla(
    x => { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], },
    [0.8],
    [-1.0],
    [1.0],
    [0.5],
    equality_count=0,
    inequality_count=1,
    step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
  )
  assert_true(solution.feasible)
  assert_true((solution.x[0] - 0.5).abs() < 1.0e-4)
  let result = @nlopt.nlopt_ld_slsqp(
    x => {
      value: x[0] * x[0],
      gradient: [2.0 * x[0]],
      constraints: {
        equalities: [],
        inequalities: [],
        equality_jacobian: [],
        inequality_jacobian: [],
      },
    },
    [0.8],
    [-1.0],
    [1.0],
    equality_count=0,
    inequality_count=0,
    max_evaluations=30,
  )
  assert_true(result.value < 1.0e-8)
}

///|
test "NLopt facade exposes NEWUOA and BOBYQA" {
  let newuoa = @nlopt.nlopt_ln_newuoa(
    x => x[0] * x[0] + x[1] * x[1],
    [0.5, 0.5],
    [0.2, 0.2],
    max_evaluations=50,
  )
  assert_true(newuoa.value < 1.0e-8)
  let bobyqa = @nlopt.nlopt_ln_bobyqa(
    x => x[0] * x[0] + x[1] * x[1],
    [0.5, 0.5],
    [-1.0, -1.0],
    [1.0, 1.0],
    [0.2, 0.2],
    max_evaluations=50,
  )
  assert_true(bobyqa.value < 1.0e-8)
}

///|
test "NLopt facade exposes composite solver aliases and options" {
  let solver : @nlopt.NloptMlslLocal = @nlopt.NloptMlslLocal::Cobyla
  let result = @nlopt.nlopt_g_mlsl(
    x => x[0] * x[0],
    [0.8],
    [-1.0],
    [1.0],
    seed=42UL,
    local_solver=solver,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=20,
  )
  assert_true(result.value < 0.1)
}
