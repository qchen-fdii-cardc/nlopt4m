///|
test "SLSQP core matches pinned C reverse-communication sequence" {
  let infinity = 1.0 / 0.0
  let state = @nlopt_slsqp.SlsqpState::new(
    [4.0, -3.0],
    [-infinity, -infinity],
    [infinity, infinity],
    0,
    0,
    1.0e-8,
    0,
  )
  let initial : @nlopt_slsqp.SlsqpEvaluation = {
    value: 34.0,
    constraints: [],
    gradient: Some([6.0, -10.0]),
    jacobian: Some([[], []]),
  }
  assert_true(state.advance(initial) is ValuesAndGradient)
  let first = state.point()
  assert_true((first[0] + 2.0).abs() < 1.0e-12)
  assert_true((first[1] - 7.0).abs() < 1.0e-12)
  let trial : @nlopt_slsqp.SlsqpEvaluation = {
    value: 34.0,
    constraints: [],
    gradient: Some([-6.0, 10.0]),
    jacobian: Some([[], []]),
  }
  assert_true(state.advance(trial) is Values)
  let second = state.point()
  assert_true((second[0] - 1.0).abs() < 1.0e-12)
  assert_true((second[1] - 2.0).abs() < 1.0e-12)
  let value : @nlopt_slsqp.SlsqpEvaluation = {
    value: 0.0,
    constraints: [],
    gradient: None,
    jacobian: None,
  }
  assert_true(state.advance(value) is Gradient)
  let gradient : @nlopt_slsqp.SlsqpEvaluation = {
    value: 0.0,
    constraints: [],
    gradient: Some([0.0, 0.0]),
    jacobian: Some([[], []]),
  }
  assert_true(state.advance(gradient) is Converged)
  assert_eq(state.iterations(), 2)
}

///|
test "SLSQP core matches pinned C equality and iteration limit" {
  let infinity = 1.0 / 0.0
  let state = @nlopt_slsqp.SlsqpState::new(
    [0.0],
    [-infinity],
    [infinity],
    1,
    1,
    1.0e-8,
    1,
  )
  let initial : @nlopt_slsqp.SlsqpEvaluation = {
    value: 4.0,
    constraints: [-1.0],
    gradient: Some([-4.0]),
    jacobian: Some([[1.0]]),
  }
  assert_true(state.advance(initial) is ValuesAndGradient)
  assert_eq(state.point(), [1.0])
  let evaluated : @nlopt_slsqp.SlsqpEvaluation = {
    value: 1.0,
    constraints: [0.0],
    gradient: Some([-2.0]),
    jacobian: Some([[1.0]]),
  }
  assert_true(state.advance(evaluated) is Gradient)
  assert_true(state.advance(evaluated) is IterationLimit)
  assert_eq(state.iterations(), 2)
}

///|
test "SLSQP core preserves pinned C relaxed restoration termination" {
  let infinity = 1.0 / 0.0
  let state = @nlopt_slsqp.SlsqpState::new(
    [0.0],
    [-infinity],
    [infinity],
    1,
    0,
    1.0e-8,
    0,
  )
  let initial : @nlopt_slsqp.SlsqpEvaluation = {
    value: 0.0,
    constraints: [-1.0],
    gradient: Some([0.0]),
    jacobian: Some([[0.0]]),
  }
  assert_true(state.advance(initial) is Converged)
  assert_eq(state.point(), [0.0])
  assert_eq(state.iterations(), 5)
}

///|
test "SLSQP core rejects missing derivatives without advancing" {
  let state = @nlopt_slsqp.SlsqpState::new(
    [1.0],
    [-2.0],
    [2.0],
    0,
    0,
    1.0e-8,
    0,
  )
  let invalid : @nlopt_slsqp.SlsqpEvaluation = {
    value: 1.0,
    constraints: [],
    gradient: None,
    jacobian: None,
  }
  try state.advance(invalid) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected missing derivatives")
  }
  let valid : @nlopt_slsqp.SlsqpEvaluation = {
    value: 1.0,
    constraints: [],
    gradient: Some([2.0]),
    jacobian: Some([[]]),
  }
  assert_true(state.advance(valid) is ValuesAndGradient)
  assert_eq(state.point(), [-1.0])
}

///|
test "SLSQP core reports positive directional derivative at zero accuracy" {
  let state = @nlopt_slsqp.SlsqpState::new([0.0], [-1.0], [1.0], 0, 0, 0.0, 0)
  let initial : @nlopt_slsqp.SlsqpEvaluation = {
    value: 0.0,
    constraints: [],
    gradient: Some([0.0]),
    jacobian: Some([[]]),
  }
  assert_true(state.advance(initial) is PositiveDirectionalDerivative)
  assert_eq(state.iterations(), 5)
}
