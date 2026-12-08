///|
test "NLopt PRAXIS matches the pinned unconstrained trajectory" {
  let trials : Array[Array[Double]] = []
  let result = @search.nlopt_ln_praxis(
    x => {
      trials.push(x.to_owned())
      (x[0] - 0.25) * (x[0] - 0.25) + 3.0 * (x[1] + 0.5) * (x[1] + 0.5)
    },
    [1.0, 1.0],
    [-@double.infinity, -@double.infinity],
    [@double.infinity, @double.infinity],
    initial_step=1.0,
    seed=42UL,
    max_evaluations=60,
  )
  let expected = [
    [1.0, 1.0],
    [1.0001726334915007, 1.0],
    [0.99982736650849935, 1.0],
    [0.24999999999935674, 1.0],
    [0.24999999999935674, 1.0001258271980473],
    [0.24999999999935674, 0.99987417280195257],
    [0.24999999999935674, 0.0],
    [0.24987791478569568, 0.0],
    [0.24999999999981143, 0.0],
    [0.25000000000026612, -1.0],
    [0.24999999999981143, 0.0],
    [0.24999999999981143, 3.0517578124976981e-05],
    [0.24999999999981143, -3.0517578124976981e-05],
    [0.24999999999969774, -0.50000000000045841],
    [0.25009128374736905, -0.50000000000045841],
    [0.25000000000017009, -0.50000000000045841],
    [0.25000000000017009, -0.50009128374812972],
    [0.25000000000017009, -0.50000000000000011],
    [0.25004897512818669, -0.4999524810604179],
    [0.24995102487120879, -0.50004751894049893],
    [0.25000000000012568, -0.50000000000004319],
    [0.2499920143783089, -0.49999558043132236],
    [0.25000798562194249, -0.50000441956876396],
    [0.25000000000002282, -0.49999999999998629],
    [0.24999558043130202, -0.50000798562180304],
  ]
  for i in 0..<expected.length() {
    for j in 0..<2 {
      if (trials[i][j] - expected[i][j]).abs() > 1.0e-11 {
        fail(
          "trial \{i + 1}, coordinate \{j}: \{trials[i][j]}, expected \{expected[i][j]}",
        )
      }
    }
  }
  let late = [
    [0.5, -0.75],
    [0.375, -0.5],
    [0.28125, -0.5],
    [0.26171875, -0.5078125],
    [0.251953125, -0.501953125],
    [0.50000000000003919, -0.75000011589533488],
  ]
  assert_eq(trials.length(), 61)
  for i in 0..<late.length() {
    for j in 0..<2 {
      if (trials[55 + i][j] - late[i][j]).abs() > 1.0e-11 {
        fail(
          "trial \{56 + i}, coordinate \{j}: \{trials[55 + i][j]}, expected \{late[i][j]}",
        )
      }
    }
  }
  assert_eq(result.termination, EvaluationLimit)
  assert_eq(result.evaluations, 61)
  assert_eq(result.x, [0.25, -0.5])
  assert_eq(result.value, 0.0)
}

///|
test "NLopt PRAXIS matches bounded and fixed-coordinate C trajectories" {
  for fixed in [false, true] {
    let points : Array[Array[Double]] = []
    let result = @search.nlopt_ln_praxis(
      x => {
        points.push(x.to_owned())
        (x[0] - 0.25) * (x[0] - 0.25) + 3.0 * (x[1] + 0.5) * (x[1] + 0.5)
      },
      [1.0, 1.0],
      [-2.0, if fixed { 1.0 } else { -3.0 }],
      [2.0, if fixed { 1.0 } else { 3.0 }],
      initial_step=1.0,
      seed=42UL,
      max_evaluations=if fixed { 30 } else { 50 },
    )
    let expected = if fixed {
      [
        [0.99999999999999989, 1.0],
        [1.0001005775868312, 1.0],
        [0.99989941566881579, 1.0],
        [-0.84493837691037565, 1.0],
        [0.098532454325313101, 1.0],
        [0.098544462737371469, 1.0],
        [0.098556471142307395, 1.0],
        [0.24803753815860893, 1.0],
        [0.24806750469661759, 1.0],
        [0.24809747112150493, 1.0],
        [0.2499992930640792, 1.0],
        [0.25196055939651785, 1.0],
      ]
    } else {
      [
        [0.99999999999999989, 1.0],
        [1.0001189223216935, 1.0],
        [0.99988106824921308, 1.0],
        [-0.84493835721461619, 1.0],
        [0.098532466283609746, 1.0],
        [0.098532466283609746, 1.0001139512906376],
        [0.098532466283609746, 0.9998860454630456],
        [0.098532466283609746, -1.5092515962741329],
        [0.098199349450663748, -1.5092515962741329],
        [0.35310864314462265, -1.5092515962741329],
        [0.59639798297367819, -2.6891050090114708],
        [0.28892907798515738, -0.93884624086705426],
      ]
    }
    for i in 0..<expected.length() {
      for j in 0..<2 {
        if (points[i][j] - expected[i][j]).abs() > 1.0e-10 {
          fail(
            "fixed=\{fixed}, trial \{i + 1}, coordinate \{j}: \{points[i][j]}, expected \{expected[i][j]}",
          )
        }
      }
    }
    assert_eq(result.termination, EvaluationLimit)
    if fixed {
      assert_eq(result.evaluations, 31)
      assert_true((result.x[0] - 0.25000000006405582).abs() < 1.0e-10)
      assert_eq(result.x[1], 1.0)
      assert_eq(result.value, 6.75)
    } else {
      assert_eq(result.evaluations, 50)
      assert_true((result.x[0] - 0.25000000000199263).abs() < 1.0e-9)
      assert_true((result.x[1] + 0.50000000000004041).abs() < 1.0e-9)
    }
  }
}

///|
test "NLopt PRAXIS evaluation, target and coordinate stops match C" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    (x[0] - 0.25) * (x[0] - 0.25) + 3.0 * (x[1] + 0.5) * (x[1] + 0.5)
  }
  let low = [-@double.infinity, -@double.infinity]
  let high = [@double.infinity, @double.infinity]
  let budget = @search.nlopt_ln_praxis(
    objective,
    [1.0, 1.0],
    low,
    high,
    initial_step=1.0,
    seed=42UL,
    max_evaluations=1,
  )
  assert_eq(budget.termination, EvaluationLimit)
  assert_eq(budget.evaluations, 2)
  assert_eq(budget.x, [1.0, 1.0])
  let target = @search.nlopt_ln_praxis(
    objective,
    [1.0, 1.0],
    low,
    high,
    initial_step=1.0,
    seed=42UL,
    max_evaluations=60,
    target_value=1.0e-8,
  )
  assert_eq(target.termination, StopValue)
  assert_eq(target.evaluations, 14)
  let tolerance = @search.nlopt_ln_praxis(
    objective,
    [1.0, 1.0],
    low,
    high,
    initial_step=1.0,
    seed=42UL,
    max_evaluations=100,
    step_tolerance={ absolute: 1.0e-5, relative: 0.0, },
  )
  assert_eq(tolerance.termination, ParameterTolerance)
  assert_eq(tolerance.evaluations, 51)
  assert_eq(tolerance.x, [0.25, -0.5])
  let function_tolerance = @search.nlopt_ln_praxis(
    objective,
    [1.0, 1.0],
    low,
    high,
    initial_step=1.0,
    seed=42UL,
    max_evaluations=100,
    value_tolerance={ absolute: 1.0e-5, relative: 0.0, },
  )
  assert_eq(function_tolerance.termination, FunctionTolerance)
  assert_eq(function_tolerance.evaluations, 50)
  assert_eq(function_tolerance.x, [0.25, -0.5])
}
