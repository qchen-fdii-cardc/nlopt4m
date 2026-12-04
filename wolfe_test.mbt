///|
test "strong Wolfe brackets, zooms, and returns a checked gradient" {
  for initial_step in [0.01, 10.0] {
    let calls = Ref(0)
    let result = @nlopt4m.strong_wolfe(
      4.0,
      [-4.0],
      [1.0],
      a => {
        calls.val += 1
        let d = a - 2.0
        (d * d, [2.0 * d])
      },
      initial_step~,
    )
    assert_eq(calls.val, result.evaluations)
    assert_true(result.value <= 4.0 - 1.0e-4 * 4.0 * result.alpha)
    assert_true(result.gradient[0].abs() <= 0.9 * 4.0)
    assert_true(result.evaluations > 1)
  }
}

///|
test "strong Wolfe rejects bad directions, invalid trials and exhaustion" {
  let calls = Ref(0)
  try
    @nlopt4m.strong_wolfe(1.0, [1.0], [1.0], _ => {
      calls.val += 1
      (0.0, [0.0])
    })
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-descent direction to fail")
  }
  assert_eq(calls.val, 0)
  try @nlopt4m.strong_wolfe(1.0, [-1.0], [1.0], _ => (0.0, [])) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid trial gradient")
  }
  try
    @nlopt4m.strong_wolfe(
      4.0,
      [-4.0],
      [1.0],
      a => ((a - 2.0) * (a - 2.0), [2.0 * (a - 2.0)]),
      initial_step=0.01,
      max_evaluations=1,
    )
  catch {
    @nlopt4m.OptimizeError::LineSearchFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected exhausted Wolfe search")
  }
}
