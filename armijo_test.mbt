///|
test "Armijo backtracking counts value-only trials" {
  let steps : Array[Double] = []
  let result = @nlopt4m.armijo(
    1.0,
    [-2.0],
    [1.0],
    alpha => {
      steps.push(alpha)
      (1.0 - alpha) * (1.0 - alpha)
    },
    initial_step=4.0,
  )
  assert_eq(steps, [4.0, 2.0, 1.0])
  assert_eq(result.alpha, 1.0)
  assert_eq(result.value, 0.0)
  assert_eq(result.evaluations, 3)
}

///|
test "Armijo rejects invalid directions and exhausted searches" {
  let calls = Ref(0)
  try
    @nlopt4m.armijo(1.0, [1.0], [1.0], _ => {
      calls.val += 1
      0.0
    })
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid direction")
  }
  assert_eq(calls.val, 0)
  try @nlopt4m.armijo(1.0, [-1.0], [1.0], _ => 1.0, max_evaluations=2) catch {
    @nlopt4m.OptimizeError::LineSearchFailed => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected line-search failure")
  }
  try
    @nlopt4m.armijo(1.0, [-1.0], [1.0], _ => {
      raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed")
    })
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected callback failure")
  }
}
