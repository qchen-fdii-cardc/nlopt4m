///|
test "NLopt random MLSL follows seeded sampling and local-search traces" {
  for seed in [42UL, 19UL] {
    let trace : Array[Array[Double]] = []
    let result = @search.nlopt_gn_mlsl(
      x => {
        trace.push(x.to_owned())
        (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed~,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      max_evaluations=80,
    )
    let expected = if seed == 42UL {
      [
        (0, 0.8, 1.8),
        (1, -0.25091976230527502, 1.9014286128198323),
        (2, 0.46398788362281018, 1.1973169683940732),
        (5, 0.46398788362281018, 1.1973169683940732),
        (8, 0.96398788362281018, 0.6973169683940732),
        (31, 0.18354659944312268, 0.7038782476909482),
        (32, -0.68796271911512696, 0.31198904067240529),
        (54, 0.20223002348641761, 1.416145155592091),
        (58, -0.63635006558579876, 0.36680901970686763),
        (79, 0.20643262848412525, 0.71091076107891538),
      ]
    } else {
      [
        (0, 0.8, 1.8),
        (1, -0.80493279650109684, 1.5224994333497126),
        (2, -0.50612405366734592, 0.27626337495263908),
        (5, -0.50612405366734592, 0.27626337495263908),
        (8, 0.2346898658316352, 0.48346090616711845),
        (28, 0.20950472464749625, 0.70023171198666134),
        (31, 0.965483829088428, 1.2713214695937052),
        (35, -0.56815348790563935, 1.0980548641685592),
        (66, -0.69578315515642397, 1.0653721611145393),
        (79, -0.97931220977950861, 1.9886096445158847),
      ]
    }
    assert_eq(trace.length(), 80)
    assert_eq(result.evaluations, 80)
    assert_true(result.termination is EvaluationLimit)
    for (index, x, y) in expected {
      if (trace[index][0] - x).abs() >= 1.0e-12 ||
        (trace[index][1] - y).abs() >= 1.0e-12 {
        fail("seed \{seed} evaluation \{index}: \{Repr(trace[index])}")
      }
    }
    let (x, y, value) = if seed == 42UL {
      (0.18354659944312268, 0.7038782476909482, 0.00031583680534208735)
    } else {
      (0.20950472464749625, 0.70023171198666134, 0.000090500861959010289)
    }
    assert_true((result.x[0] - x).abs() < 1.0e-12)
    assert_true((result.x[1] - y).abs() < 1.0e-12)
    assert_true((result.value - value).abs() < 1.0e-12)
  }
}

///|
test "NLopt MLSL handles fixed domains and initial stopping" {
  let tolerance : @common.Tolerance = { absolute: 0.0, relative: 0.05, }
  let fixed = @search.nlopt_gn_mlsl(
    x => x[0] * x[0],
    [0.5],
    [0.5],
    [0.5],
    seed=42UL,
    local_step_tolerance=tolerance,
    max_evaluations=8,
  )
  assert_true(fixed.termination is EvaluationLimit)
  assert_eq(fixed.evaluations, 8)
  let budget = @search.nlopt_gn_mlsl(
    x => x[0] * x[0],
    [0.5],
    [-1.0],
    [1.0],
    seed=42UL,
    local_step_tolerance=tolerance,
    max_evaluations=1,
    target_value=1.0,
  )
  assert_true(budget.termination is EvaluationLimit)
  assert_eq(budget.evaluations, 1)
  let target = @search.nlopt_gn_mlsl(
    x => x[0] * x[0],
    [0.5],
    [-1.0],
    [1.0],
    seed=42UL,
    local_step_tolerance=tolerance,
    target_value=1.0,
  )
  assert_true(target.termination is StopValue)
  assert_eq(target.evaluations, 1)
}

///|
test "NLopt MLSL plateau keeps the newest best sampled point" {
  let trace : Array[Array[Double]] = []
  let result = @search.nlopt_gn_mlsl(
    x => {
      trace.push(x.to_owned())
      1.0
    },
    [0.0, 0.0],
    [-1.0, -1.0],
    [1.0, 1.0],
    seed=42UL,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=20,
  )
  assert_eq(result.evaluations, 20)
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.local_searches, 2)
  assert_true((result.x[0] - -0.88383277566360108).abs() < 1.0e-12)
  assert_true((result.x[1] - 0.73235229154987036).abs() < 1.0e-12)
  assert_eq(trace[5], trace[4])
  assert_eq(trace[16], trace[3])
}

///|
test "NLopt MLSL samples fixed coordinates in partially fixed boxes" {
  let result = @search.nlopt_gn_mlsl(
    x => {
      assert_eq(x[1], 2.0)
      (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[2] - 0.7) * (x[2] - 0.7)
    },
    [0.8, 2.0, 1.8],
    [-1.0, 2.0, 0.0],
    [1.0, 2.0, 2.0],
    seed=42UL,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=80,
  )
  assert_eq(result.evaluations, 80)
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.x[1], 2.0)
  assert_true((result.x[0] - 0.19863303895071382).abs() < 1.0e-12)
  assert_true((result.x[2] - 0.69631114991661303).abs() < 1.0e-12)
  assert_true((result.value - 0.000042691427323376867).abs() < 1.0e-12)
}

///|
test "NLopt MLSL shares a custom population budget with the local solver" {
  let trace : Array[Array[Double]] = []
  let result = @search.nlopt_gn_mlsl(
    x => {
      trace.push(x.to_owned())
      (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
    },
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    seed=42UL,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    population_size=1,
    max_evaluations=15,
  )
  assert_eq(result.evaluations, 15)
  assert_eq(result.local_searches, 1)
  assert_true(result.termination is EvaluationLimit)
  assert_eq(trace[2], trace[0])
  assert_true((result.x[0] - 0.80000000000000027).abs() < 1.0e-12)
  assert_true((result.x[1] - 0.52500000000000102).abs() < 1.0e-12)
  assert_true((result.value - 0.45187499999999925).abs() < 1.0e-12)
}

///|
test "NLopt MLSL validates local tolerance before evaluation" {
  let calls = Ref(0)
  try
    @search.nlopt_gn_mlsl(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
      local_step_tolerance={ absolute: 0.0, relative: 0.0, },
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid local tolerance")
  }
  assert_eq(calls.val, 0)
}

///|
test "NLopt MLSL reproduces one-dimensional clustering behavior" {
  let result = @search.nlopt_gn_mlsl(
    x => (x[0] - 0.2) * (x[0] - 0.2),
    [0.8],
    [-1.0],
    [1.0],
    seed=42UL,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=35,
  )
  assert_eq(result.evaluations, 35)
  assert_true(result.termination is EvaluationLimit)
  assert_true((result.x[0] - 0.19836288362281018).abs() < 1.0e-12)
  assert_true((result.value - 2.6801500324631502e-6).abs() < 1.0e-12)
}

///|
test "NLopt MLSL can use the NLopt-derived Subplex subsidiary solver" {
  let trace : Array[Array[Double]] = []
  let result = @search.nlopt_gn_mlsl(
    x => {
      trace.push(x.to_owned())
      (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
    },
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    seed=42UL,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    local_solver=Subplex,
    max_evaluations=80,
  )
  let expected = [
    (5, 0.46398788362281018, 1.1973169683940732),
    (25, 0.15637069612281018, 0.7109888433940732),
    (26, 0.15637069612281018, 0.5859888433940732),
    (50, 0.20242172151343518, 0.7014063238628232),
    (51, -0.68796271911512696, 0.31198904067240529),
    (67, 0.24449243665412251, 0.72878689969569665),
    (79, 0.19832676472633126, 0.6931397143844944),
  ]
  assert_eq(result.evaluations, 80)
  assert_eq(result.local_searches, 2)
  assert_true(result.termination is EvaluationLimit)
  for (index, x, y) in expected {
    assert_true((trace[index][0] - x).abs() < 1.0e-12)
    assert_true((trace[index][1] - y).abs() < 1.0e-12)
  }
  assert_true((result.x[0] - 0.20242172151343518).abs() < 1.0e-12)
  assert_true((result.x[1] - 0.7014063238628232).abs() < 1.0e-12)
  assert_true((result.value - 1.179797551007301e-5).abs() < 1.0e-12)
}

///|
test "NLopt Sobol MLSL matches subsidiary solver reference traces" {
  for local_solver in [@search.NloptMlslLocal::NelderMead, Subplex] {
    for seed in [42UL, 19UL] {
      let trace : Array[Array[Double]] = []
      let result = @search.nlopt_gn_mlsl_lds(
        x => {
          trace.push(x.to_owned())
          (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
        },
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        seed~,
        local_solver~,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
      let expected = if local_solver is NelderMead {
        [
          (1, 0.1875, 1.9375),
          (4, -0.0625, 0.1875),
          (5, 0.6875, 0.4375),
          (27, 0.19300079345703125, 0.6960906982421875),
          (32, 0.9375, 1.1875),
          (44, -0.4375, 0.5625),
          (79, 0.71875, 1.90625),
        ]
      } else {
        [
          (1, 0.1875, 1.9375),
          (4, -0.0625, 0.1875),
          (5, 0.6875, 0.4375),
          (20, 0.156494140625, 0.67333984375),
          (52, 0.20012474060058594, 0.69889450073242188),
          (53, 0.9375, 1.1875),
          (79, 0.1298828125, 0.71240234375),
        ]
      }
      assert_eq(result.evaluations, 80)
      assert_true(result.termination is EvaluationLimit)
      for (index, x, y) in expected {
        assert_true((trace[index][0] - x).abs() < 1.0e-12)
        assert_true((trace[index][1] - y).abs() < 1.0e-12)
      }
      let (x, y, value) = if local_solver is NelderMead {
        (0.19300079345703125, 0.6960906982421875, 0.000094836812932043375)
      } else {
        (0.20012474060058594, 0.69889450073242188, 0.0000036819461092815556)
      }
      assert_true((result.x[0] - x).abs() < 1.0e-12)
      assert_true((result.x[1] - y).abs() < 1.0e-12)
      assert_true((result.value - value).abs() < 1.0e-12)
    }
  }
}

///|
test "NLopt Sobol MLSL validates dimension and handles fixed boxes" {
  let tolerance : @common.Tolerance = { absolute: 0.0, relative: 0.05, }
  let fixed = @search.nlopt_gn_mlsl_lds(
    _ => 1.0,
    [0.0, 0.0],
    [0.0, 0.0],
    [0.0, 0.0],
    local_step_tolerance=tolerance,
    max_evaluations=8,
  )
  assert_true(fixed.termination is EvaluationLimit)
  assert_eq(fixed.evaluations, 8)
  let calls = Ref(0)
  try
    @search.nlopt_gn_mlsl_lds(
      _ => {
        calls.val += 1
        0.0
      },
      Array::make(1112, 0.0),
      Array::make(1112, -1.0),
      Array::make(1112, 1.0),
      local_step_tolerance=tolerance,
      max_evaluations=1,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unsupported Sobol dimension")
  }
  assert_eq(calls.val, 0)
}

///|
test "NLopt Sobol MLSL skip depends on population size" {
  let trace : Array[Array[Double]] = []
  let result = @search.nlopt_gn_mlsl_lds(
    x => {
      trace.push(x.to_owned())
      (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
    },
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    population_size=20,
    max_evaluations=3,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(trace[1], [0.09375, 1.53125])
  assert_eq(trace[2], [0.59375, 0.03125])
}
