///|
fn solver_trace_case(
  nonlinear : Bool,
  expected : Array[Array[Double]],
  best : Array[Double],
  best_value : Double,
) -> Unit raise {
  let scaled = @nlopt_bobyqa.scale_problem(
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [0.5, 0.5],
    1.0e-5,
    [0.0, 0.0],
  )
  let samples : Array[Array[Double]] = []
  let result = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => {
      samples.push(x.to_owned())
      (x[0] + 0.3) * (x[0] + 0.3) +
      2.0 * (x[1] - 0.4) * (x[1] - 0.4) +
      x[0] * x[1] +
      (if nonlinear {
        0.3 * x[0] * x[0] * x[0] * x[0] + 0.2 * x[1] * x[1] * x[1]
      } else {
        0.0
      })
    },
    expected.length(),
    1000,
    None,
    None,
  )
  assert_eq(result.stop, EvaluationLimit)
  assert_eq(result.evaluations, expected.length())
  assert_eq(samples.length(), expected.length())
  for k in 0..<expected.length() {
    for i in 0..<2 {
      assert_true((samples[k][i] - expected[k][i]).abs() < 1.0e-10)
    }
  }
  for i in 0..<2 {
    assert_true((result.point[i] - best[i]).abs() < 1.0e-10)
  }
  assert_true((result.value - best_value).abs() < 1.0e-10)
}

///|
test "BOBYQA solver follows pinned quadratic and nonquadratic C traces" {
  solver_trace_case(
    false,
    [
      [0.0, 0.0],
      [0.5, 0.0],
      [0.0, 0.5],
      [-0.5, 0.0],
      [0.0, -0.5],
      [-0.5, 0.5],
      [-0.57142857142857129, 0.54285714285714282],
      [-0.54269826531506982, 0.58377864711376193],
      [-0.59545530402681834, 0.58670592984894376],
      [-0.61751164021527594, 0.52345738071427494],
      [-0.571495255910209, 0.53785758755892787],
      [-0.56644327189462107, 0.54247401290948039],
    ],
    [-0.57142857142857129, 0.54285714285714282],
    -0.19571428571428573,
  )
  solver_trace_case(
    true,
    [
      [0.0, 0.0],
      [0.5, 0.0],
      [0.0, 0.5],
      [-0.5, 0.0],
      [0.0, -0.5],
      [-0.5, 0.5],
      [-0.51973684210526283, 0.51743421052631555],
      [-0.46770907998304317, 0.53817455283901172],
      [-0.46736125963708014, 0.47841940607698169],
      [-0.44581019572369274, 0.43330231791516555],
      [-0.47838361451271832, 0.48275864077323871],
      [-0.48211103456876875, 0.47942602322456124],
      [-0.47583268102687004, 0.48373145757204178],
      [-0.47083560079404851, 0.48390230588705896],
      [-0.47479014956804755, 0.47884135244460679],
    ],
    [-0.47583268102687004, 0.48373145757204178],
    -0.14721857143789902,
  )
}

///|
test "BOBYQA solver converges with pinned stopping behavior" {
  let scaled = @nlopt_bobyqa.scale_problem(
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [0.5, 0.5],
    1.0e-5,
    [0.0, 0.0],
  )
  let result = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => {
      (x[0] + 0.3) * (x[0] + 0.3) +
      2.0 * (x[1] - 0.4) * (x[1] - 0.4) +
      x[0] * x[1] +
      0.3 * x[0] * x[0] * x[0] * x[0] +
      0.2 * x[1] * x[1] * x[1]
    },
    100,
    1000,
    None,
    None,
  )
  assert_eq(result.stop, ParameterTolerance)
  assert_eq(result.evaluations, 27)
  assert_true((result.point[0] + 0.47694611071905491).abs() < 1.0e-8)
  assert_true((result.point[1] - 0.48408568509058308).abs() < 1.0e-8)
  assert_true((result.value + 0.14722021097466798).abs() < 1.0e-12)
}

///|
fn bobyqa_test_quadratic(x : ArrayView[Double]) -> Double {
  (x[0] + 0.3) * (x[0] + 0.3) + 2.0 * (x[1] - 0.4) * (x[1] - 0.4) + x[0] * x[1]
}

///|
test "BOBYQA solver stops and box boundary match pinned C" {
  let scaled = @nlopt_bobyqa.scale_problem(
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [0.5, 0.5],
    1.0e-5,
    [0.0, 0.0],
  )
  let short = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => bobyqa_test_quadratic(x),
    3,
    1000,
    None,
    None,
  )
  assert_eq(short.stop, EvaluationLimit)
  assert_eq(short.evaluations, 3)
  assert_eq(short.point, [0.0, 0.5])
  let initial_target = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => bobyqa_test_quadratic(x),
    100,
    1000,
    Some(-0.18),
    None,
  )
  assert_eq(initial_target.stop, StopValue)
  assert_eq(initial_target.evaluations, 6)
  assert_eq(initial_target.point, [-0.5, 0.5])
  let target = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => bobyqa_test_quadratic(x),
    100,
    1000,
    Some(-0.195),
    None,
  )
  assert_eq(target.stop, StopValue)
  assert_eq(target.evaluations, 7)
  let ftol = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => bobyqa_test_quadratic(x),
    100,
    1000,
    None,
    Some({ absolute: 0.1, relative: 0.0, }),
  )
  assert_eq(ftol.stop, FunctionTolerance)
  assert_eq(ftol.evaluations, 7)
  for result in [target, ftol] {
    assert_true((result.point[0] + 0.57142857142857129).abs() < 1.0e-12)
    assert_true((result.point[1] - 0.54285714285714282).abs() < 1.0e-12)
  }
  let boundary = @nlopt_bobyqa.scale_problem(
    [0.0, 2.0],
    [0.0, -2.0],
    [2.0, 2.0],
    [0.5, 0.5],
    1.0e-5,
    [0.0, 0.0],
  )
  let result = @nlopt_bobyqa.solve(
    boundary,
    5,
    x => bobyqa_test_quadratic(x),
    100,
    1000,
    None,
    None,
  )
  assert_eq(result.stop, ParameterTolerance)
  assert_eq(result.evaluations, 19)
  assert_eq(result.point[0], 0.0)
  assert_true((result.point[1] - 0.4).abs() < 1.0e-12)
  assert_true((result.value - 0.09).abs() < 1.0e-12)
}

///|
test "BOBYQA solver respects its iteration limit and rejects nonfinite values" {
  let scaled = @nlopt_bobyqa.scale_problem(
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    [0.5, 0.5],
    1.0e-5,
    [0.0, 0.0],
  )
  let limited = @nlopt_bobyqa.solve(
    scaled,
    6,
    x => bobyqa_test_quadratic(x),
    100,
    1,
    None,
    None,
  )
  assert_eq(limited.stop, IterationLimit)
  assert_eq(limited.evaluations, 6)
  let mut count = 0
  try
    @nlopt_bobyqa.solve(
      scaled,
      6,
      x => {
        count += 1
        if count == 7 {
          0.0 / 0.0
        } else {
          bobyqa_test_quadratic(x)
        }
      },
      100,
      100,
      None,
      None,
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => assert_eq(count, 7)
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected nonfinite objective error")
  }
}
