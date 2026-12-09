///|
test "random and Sobol MLSL with SLSQP match pinned C trajectories" {
  for sobol in [false, true] {
    let trace : Array[Array[Double]] = []
    let result = @search.nlopt_mlsl_slsqp(
      x => {
        trace.push(x.to_owned())
        (
          (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7),
          [2.0 * (x[0] - 0.2), 6.0 * (x[1] - 0.7)],
        )
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed=42UL,
      sobol~,
      local_step_tolerance={ absolute: 0.0, relative: 0.05, },
      max_evaluations=80,
    )
    let checkpoints = if sobol {
      [
        (1, 0.1875, 1.9375),
        (2, 0.6875, 0.4375),
        (5, 0.6875, 0.4375),
        (7, 0.4865129156517306, 0.75959468645555994),
        (12, 0.2, 0.7),
        (25, -0.4375, 0.5625),
        (79, -0.703125, 1.546875),
      ]
    } else {
      [
        (1, -0.25091976230527502, 1.9014286128198323),
        (2, 0.46398788362281018, 1.1973169683940732),
        (5, 0.46398788362281018, 1.1973169683940732),
        (7, 0.24196790608096819, 0.69383119702977469),
        (12, 0.2, 0.7),
        (24, -0.63635006558579876, 0.36680901970686763),
        (79, 0.85939530468514613, 1.6162407591288339),
      ]
    }

    assert_true(result.termination is EvaluationLimit)
    assert_eq(result.evaluations, 80)
    assert_eq(trace.length(), 80)
    assert_true((result.x[0] - 0.2).abs() < 1.0e-12)
    assert_true((result.x[1] - 0.7).abs() < 1.0e-12)
    assert_true(result.value < 1.0e-24)
    for (index, x, y) in checkpoints {
      assert_true((trace[index][0] - x).abs() < 1.0e-12)
      assert_true((trace[index][1] - y).abs() < 1.0e-12)
    }
  }
}

///|
test "MLSL returns the previous round best on SLSQP failure" {
  let result = @search.nlopt_mlsl_slsqp(
    x => (x[0] * x[0] + x[1] * x[1], [2.0 * x[0], 2.0 * x[1]]),
    [0.8, 1.8],
    [-1.0, -2.0],
    [1.0, 2.0],
    seed=42UL,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    max_evaluations=80,
  )
  assert_true(result.termination is LocalFailure(RoundoffLimited))
  assert_eq(result.evaluations, 9)
  assert_eq(result.x, [0.8, 1.8])
  assert_true((result.value - 3.88).abs() < 1.0e-12)
}

///|
test "MLSL SLSQP shares the evaluation budget" {
  for sobol in [false, true] {
    for budget in [5, 10, 15] {
      let result = @search.nlopt_mlsl_slsqp(
        x => {
          (
            (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7),
            [2.0 * (x[0] - 0.2), 6.0 * (x[1] - 0.7)],
          )
        },
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        seed=42UL,
        sobol~,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=budget,
      )
      let (x, y) = if budget == 15 {
        (0.2, 0.7)
      } else if budget == 10 && sobol {
        (0.4865129156517306, 0.75959468645555994)
      } else if budget == 10 {
        (0.24196790608096819, 0.69383119702977469)
      } else if sobol {
        (0.6875, 0.4375)
      } else {
        (0.46398788362281018, 1.1973169683940732)
      }
      assert_eq(result.evaluations, budget)
      assert_true(result.termination is EvaluationLimit)
      assert_true((result.x[0] - x).abs() < 1.0e-12)
      assert_true((result.x[1] - y).abs() < 1.0e-12)
    }
  }
}

///|
test "MLSL SLSQP validates sampling gradients" {
  try
    @search.nlopt_mlsl_slsqp(_ => (0.0, []), [0.0], [-1.0], [1.0], local_step_tolerance={
      absolute: 0.0,
      relative: 0.05,
    })
  catch {
    @common.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid gradient")
  }
  let mut called = false
  try
    @nlopt4m.nlopt_mlsl_slsqp(
      _ => {
        called = true
        (0.0, [0.0])
      },
      [0.0],
      [-1.0],
      [1.0],
      local_step_tolerance={ absolute: 0.0, relative: 0.0, },
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid local tolerance")
  }
  assert_false(called)
}
