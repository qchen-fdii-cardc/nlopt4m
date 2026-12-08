///|
test "unconstrained MMA matches pinned C trajectory and stops" {
  let expected_trace = [
    [1.0, 1.0],
    [-0.13148290817867014, -1.475538527282747],
    [0.16162820349972745, 0.09704507062331591],
    [0.19064875423871822, -0.66278666305465583],
    [0.20304053506171865, -0.46073526642826351],
    [0.21011290605380512, -0.49989262617045638],
    [0.26720744524525136, -0.50099113344288249],
    [0.2511955375277497, -0.49469145195746178],
    [0.25039335285643421, -0.51837543269798569],
    [0.25103361615198372, -0.4995297082698375],
  ]
  let expected_points = [
    [0.25086699215339142, -0.5000413207466945],
    [0.25, -0.5],
    [0.25000000726124644, -0.49999999994909994],
    [0.25103361615198372, -0.4995297082698375],
  ]
  let expected_calls = [12, 42, 24, 10]
  let expected_stops : Array[@nlopt_mma.UnconstrainedStop] = [
    EvaluationLimit,
    FunctionTolerance,
    ParameterTolerance,
    StopValue,
  ]
  for case in 0..<4 {
    let trace : Array[Array[Double]] = []
    let result = @nlopt_mma.unconstrained_minimize(
      [1.0, 1.0],
      [-2.0, -3.0],
      [2.0, 3.0],
      x => {
        trace.push(x.to_owned())
        let a = x[0] - 0.25
        let b = x[1] + 0.5
        (a * a + 3.0 * b * b, [2.0 * a, 6.0 * b])
      },
      max_evaluations=if case == 0 { 12 } else { 200 },
      ftol_relative=if case == 1 { 1.0e-8 } else { 0.0 },
      xtol_absolute?=if case == 2 { Some([1.0e-6, 1.0e-6]) } else { None },
      stop_value?=if case == 3 { Some(1.0e-5) } else { None },
    )
    assert_eq(result.evaluations, expected_calls[case])
    assert_eq(result.stop, expected_stops[case])
    for j in 0..<2 {
      assert_true((result.point[j] - expected_points[case][j]).abs() < 1.0e-12)
    }
    for i in 0..<expected_trace.length() {
      for j in 0..<2 {
        assert_true((trace[i][j] - expected_trace[i][j]).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "unconstrained MMA propagates invalid callback data" {
  try
    @nlopt_mma.unconstrained_minimize(
      [0.0],
      [-1.0],
      [1.0],
      _ => (0.0, []),
      max_evaluations=2,
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid gradient error")
  }
}

///|
test "MMA recursive dual yields pinned C first constrained trial" {
  let model : @nlopt_mma.DualModel = {
    point: [0.0],
    lower: [-2.0],
    upper: [2.0],
    sigma: [2.0],
    objective: 0.0,
    objective_gradient: [0.0],
    rho: 1.0,
    constraints: [1.0],
    constraint_gradients: [[-1.0]],
    constraint_rho: [1.0],
  }
  let dual = @nlopt_mma.unconstrained_minimize(
    [0.0],
    [0.0],
    [1.0e40],
    multipliers => {
      let sample = @nlopt_mma.dual_evaluate(model, multipliers)
      (sample.value, sample.gradient)
    },
    max_evaluations=100000,
    ftol_relative=1.0e-14,
  )
  let candidate = @nlopt_mma.dual_evaluate(model, dual.point)
  assert_true((candidate.point[0] - 1.0).abs() < 1.0e-12)
}

///|
test "unconstrained MMA copies reused gradient buffers" {
  let buffer = [0.0, 0.0]
  let result = @nlopt_mma.unconstrained_minimize(
    [1.0, 1.0],
    [-2.0, -3.0],
    [2.0, 3.0],
    x => {
      let a = x[0] - 0.25
      let b = x[1] + 0.5
      buffer[0] = 2.0 * a
      buffer[1] = 6.0 * b
      (a * a + 3.0 * b * b, buffer)
    },
    max_evaluations=12,
  )
  assert_true((result.point[0] - 0.25086699215339142).abs() < 1.0e-12)
  assert_true((result.point[1] - -0.5000413207466945).abs() < 1.0e-12)
}

///|
test "unconstrained MMA honors budget before target and fixed coordinates" {
  let first = @nlopt_mma.unconstrained_minimize(
    [1.0],
    [1.0],
    [1.0],
    x => (x[0] * x[0], [2.0 * x[0]]),
    max_evaluations=1,
    stop_value=2.0,
  )
  assert_eq(first.evaluations, 1)
  assert_eq(first.stop, EvaluationLimit)
  let fixed = @nlopt_mma.unconstrained_minimize(
    [1.0],
    [1.0],
    [1.0],
    x => (x[0] * x[0], [2.0 * x[0]]),
    max_evaluations=10,
    ftol_relative=1.0e-8,
  )
  assert_eq(fixed.point, [1.0])
  assert_eq(fixed.evaluations, 2)
  assert_eq(fixed.stop, FunctionTolerance)
}
