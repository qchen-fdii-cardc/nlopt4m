///|
test "MLSL with COBYLA matches selected reference trajectories" {
  for sobol in [false, true] {
    let trace : Array[Array[Double]] = []
    let objective : (ArrayView[Double]) -> Double raise = x => {
      trace.push(x.to_owned())
      (x[0] - 0.2) * (x[0] - 0.2) + 3.0 * (x[1] - 0.7) * (x[1] - 0.7)
    }
    let result = if sobol {
      @search.nlopt_gn_mlsl_lds(
        objective,
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        local_solver=Cobyla,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
    } else {
      @search.nlopt_gn_mlsl(
        objective,
        [0.8, 1.8],
        [-1.0, 0.0],
        [1.0, 2.0],
        seed=42UL,
        local_solver=Cobyla,
        local_step_tolerance={ absolute: 0.0, relative: 0.05, },
        max_evaluations=80,
      )
    }
    let expected = if sobol {
      [
        (5, 0.6875, 0.4375),
        (10, 0.65784246651050238, 0.69487777275462748),
        (20, 0.22350743513203805, 0.67348050090993083),
        (50, 0.22329930007683887, 0.70588018113251194),
        (75, 0.65625, 0.96875),
      ]
    } else {
      [
        (5, 0.46398788362281018, 1.1973169683940732),
        (10, 0.57303118658815322, 0.59266297742787977),
        (20, -0.68796271911512696, 0.31198904067240529),
        (50, 0.12433543374861114, 0.58884914058694482),
        (75, 0.36846605302431379, 0.88030498747920261),
      ]
    }
    assert_eq(trace.length(), 80)
    assert_eq(result.evaluations, 80)
    assert_true(result.termination is EvaluationLimit)
    for (index, x, y) in expected {
      assert_true((trace[index][0] - x).abs() < 1.0e-10)
      assert_true((trace[index][1] - y).abs() < 1.0e-10)
    }
    let (x, y) = if sobol {
      (0.18488501115328598, 0.70454393995307785)
    } else {
      (0.20166016135681838, 0.69696753160517033)
    }
    assert_true((result.x[0] - x).abs() < 1.0e-10)
    assert_true((result.x[1] - y).abs() < 1.0e-10)
  }
}

///|
test "MLSL with COBYLA respects a short shared budget" {
  let result = @search.nlopt_gn_mlsl(
    x => x[0] * x[0] + x[1] * x[1],
    [0.8, 0.8],
    [-1.0, -1.0],
    [1.0, 1.0],
    seed=42UL,
    local_solver=Cobyla,
    local_step_tolerance={ absolute: 0.0, relative: 0.05, },
    population_size=1,
    max_evaluations=3,
  )
  assert_eq(result.evaluations, 3)
  assert_eq(result.local_searches, 1)
  assert_true(result.termination is EvaluationLimit)
}
