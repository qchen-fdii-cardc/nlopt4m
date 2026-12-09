///|
test "NLopt AGS matches pinned C initialization, budgets and trajectories" {
  for constrained in [false, true] {
    let budgets = [1, 2, 3, 5, 10, 20, 80]
    let expected_calls = if constrained {
      [1, 1, 1, 2, 5, 9, 23]
    } else {
      [3, 3, 3, 5, 10, 20, 80]
    }
    let expected_x = if constrained {
      [
        0.8, 0.8, 0.8, 0.999755859375, 0.750244140625, 0.500244140625, 0.500244140625,
      ]
    } else {
      [
        0.000244140625, 0.000244140625, 0.000244140625, 0.499755859375, 0.499755859375,
        0.141845703125, 0.173095703125,
      ]
    }

    let expected_y = if constrained {
      [
        1.8, 1.8, 1.8, 0.999755859375, 0.250244140625, 0.750244140625, 0.750244140625,
      ]
    } else {
      [
        1.000244140625, 1.000244140625, 1.000244140625, 0.499755859375, 0.499755859375,
        0.737060546875, 0.680908203125,
      ]
    }
    for i in 0..<budgets.length() {
      let trace : Array[Array[Double]] = []
      let constraints : Array[(ArrayView[Double]) -> Double raise] = if constrained {
        [x => x[0] - 0.5]
      } else {
        []
      }
      let result = @nlopt4m.nlopt_gn_ags(
        x => {
          trace.push(x.to_owned())
          (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
        },
        constraints,
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        max_evaluations=budgets[i],
      )
      assert_eq(result.evaluations, expected_calls[i])
      assert_eq(trace.length(), expected_calls[i])
      assert_eq(result.trials, budgets[i].max(3))
      assert_true((result.x[0] - expected_x[i]).abs() < 1.0e-12)
      assert_true((result.x[1] - expected_y[i]).abs() < 1.0e-12)
      if constrained && budgets[i] <= 3 {
        assert_true(result.termination is NoFeasiblePoint)
        assert_false(result.feasibility_known)
        assert_true(result.value is None)
      } else {
        assert_true(result.termination is EvaluationLimit)
        assert_true(result.feasible)
      }
      if budgets[i] == 20 {
        let expected = if constrained {
          [
            (0, 0.999755859375, 0.999755859375),
            (6, 0.500244140625, 0.750244140625),
          ]
        } else {
          [
            (0, 0.000244140625, 1.000244140625),
            (5, 0.354736328125, 1.593994140625),
            (10, 0.141845703125, 0.737060546875),
          ]
        }
        for (index, x, y) in expected {
          assert_true((trace[index][0] - x).abs() < 1.0e-12)
          assert_true((trace[index][1] - y).abs() < 1.0e-12)
        }
      }
    }
  }
}

///|
test "NLopt AGS target stop still evaluates three trials" {
  let result = @search.nlopt_gn_ags(
    x => (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7),
    [],
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    max_evaluations=80,
    target_value=1.0,
  )
  assert_true(result.termination is Success)
  assert_eq(result.evaluations, 3)
  assert_eq(result.trials, 3)
  assert_eq(result.x, [0.000244140625, 1.000244140625])
}

///|
test "NLopt AGS eliminates a fixed coordinate" {
  let trace : Array[Array[Double]] = []
  let result = @search.nlopt_gn_ags(
    x => {
      trace.push(x.to_owned())
      (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
    },
    [],
    [0.8, 0.25],
    [-1.0, 0.25],
    [1.0, 0.25],
    max_evaluations=20,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 20)
  assert_true((result.x[0] - 0.21168422518493801).abs() < 1.0e-12)
  assert_eq(result.x[1], 0.25)
  assert_true(trace.all(point => point[1] == 0.25))
  assert_eq(trace[0][0], 0.0)
  assert_eq(trace[1][0], -0.5)
}

///|
test "NLopt AGS all-fixed domain leaves constraints unchecked" {
  let objective_calls = Ref(0)
  let constraint_calls = Ref(0)
  let result = @search.nlopt_gn_ags(
    x => {
      objective_calls.val += 1
      (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
    },
    [
      x => {
        constraint_calls.val += 1
        x[0] - 0.5
      },
    ],
    [0.8, 0.25],
    [0.8, 0.25],
    [0.8, 0.25],
    max_evaluations=20,
  )
  assert_true(result.termination is FixedDomain)
  assert_false(result.feasibility_known)
  assert_eq(result.value, Some(0.5625))
  assert_eq(result.evaluations, 0)
  assert_eq(result.objective_calls, 1)
  assert_eq(objective_calls.val, 1)
  assert_eq(constraint_calls.val, 0)
  assert_eq(result.constraint_evaluations, [0])
  let unconstrained = @search.nlopt_gn_ags(x => x[0] * x[0], [], [0.5], [0.5], [
    0.5,
  ])
  assert_true(unconstrained.feasibility_known && unconstrained.feasible)
}

///|
test "NLopt AGS evaluates multiple constraints sequentially" {
  let result = @search.nlopt_gn_ags(
    x => (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7),
    [x => x[0] - 0.5, x => x[1] - 0.8],
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    max_evaluations=80,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_true(result.feasibility_known && result.feasible)
  assert_eq(result.constraint_evaluations, [80, 26])
  assert_eq(result.evaluations, 14)
  assert_eq(result.x, [0.500244140625, 0.812744140625])
}

///|
test "NLopt AGS strict target and infeasible domain" {
  let equal_target = @search.nlopt_gn_ags(
    _ => 1.0,
    [],
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    max_evaluations=5,
    target_value=1.0,
  )
  assert_true(equal_target.termination is EvaluationLimit)
  assert_eq(equal_target.evaluations, 5)
  let impossible = @search.nlopt_gn_ags(
    _ => 1.0,
    [_ => -1.0],
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    max_evaluations=20,
  )
  assert_true(impossible.termination is NoFeasiblePoint)
  assert_false(impossible.feasibility_known)
  assert_true(impossible.value is None)
  assert_eq(impossible.x, [0.8, 1.8])
  assert_eq(impossible.evaluations, 0)
  assert_eq(impossible.constraint_evaluations, [20])
}

///|
test "NLopt AGS rejects invalid callback values" {
  try
    @search.nlopt_gn_ags(_ => 1.0, [_ => 0.0 / 0.0], [0.0], [-1.0], [1.0])
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected non-finite constraint failure")
  }
  try @search.nlopt_gn_ags(_ => 0.0 / 0.0, [], [0.0], [0.0], [0.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected non-finite objective failure")
  }
}
