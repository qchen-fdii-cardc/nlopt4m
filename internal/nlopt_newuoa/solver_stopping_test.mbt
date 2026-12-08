///|
test "NEWUOA solver reaches the C quadratic minimum" {
  for bounded in [false, true] {
    let result = @nlopt_newuoa.solve(
      [0.1, -0.2],
      5,
      0.5,
      1.0e-6,
      if bounded {
        Some([-0.3, -0.6][:])
      } else {
        None
      },
      if bounded {
        Some([0.6, 0.4][:])
      } else {
        None
      },
      x => {
        (x[0] - 0.3) * (x[0] - 0.3) +
        2.0 * (x[1] + 0.4) * (x[1] + 0.4) +
        0.3 * x[0] * x[1]
      },
      100,
      1000,
      None,
      None,
    )
    assert_true(
      result.stop is Success,
      msg="unexpected stop \{Repr(result.stop)}",
    )
    assert_true((result.point[0] - 0.36409607395275734).abs() < 5.0e-5)
    assert_true((result.point[1] + 0.42730720560217927).abs() < 5.0e-5)
    assert_true((result.value + 0.041074589127686426).abs() < 1.0e-8)
  }
}

///|
test "NEWUOA solver propagates early and iterative stop conditions" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    (x[0] - 0.3) * (x[0] - 0.3) +
    2.0 * (x[1] + 0.4) * (x[1] + 0.4) +
    0.3 * x[0] * x[1]
  }
  let early = @nlopt_newuoa.solve(
    [0.1, -0.2],
    5,
    0.5,
    1.0e-6,
    None,
    None,
    objective,
    2,
    100,
    None,
    None,
  )
  assert_true(early.stop is EvaluationLimit)
  assert_eq(early.evaluations, 2)
  assert_eq(early.point, [0.1, -0.2])
  let target = @nlopt_newuoa.solve(
    [0.1, -0.2],
    5,
    0.5,
    1.0e-6,
    None,
    None,
    objective,
    100,
    100,
    Some(0.0),
    None,
  )
  assert_true(target.stop is StopValue)
  assert_eq(target.evaluations, 6)
  assert_true((target.value - -0.03933).abs() < 1.0e-12)
  let tolerance = @nlopt_newuoa.solve(
    [0.1, -0.2],
    5,
    0.5,
    1.0e-6,
    None,
    None,
    objective,
    100,
    100,
    None,
    Some({ absolute: 1.0, relative: 0.0, }),
  )
  assert_true(tolerance.stop is FunctionTolerance)
  assert_eq(tolerance.evaluations, 6)
  let limited = @nlopt_newuoa.solve(
    [0.1, -0.2],
    5,
    0.5,
    1.0e-6,
    None,
    None,
    objective,
    100,
    1,
    None,
    None,
  )
  assert_true(limited.stop is IterationLimit)
  assert_eq(limited.evaluations, 6)
}
