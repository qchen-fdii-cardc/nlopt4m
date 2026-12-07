///|
test "gradient MLSL shares callback counts and reaches a bounded target" {
  let calls = Ref(0)
  let result = @nlopt4m.mlsl_projected_gradient(
    x => {
      calls.val += 1
      assert_eq(x[1], 3.0)
      let difference = x[0] - 0.25
      (difference * difference, [2.0 * difference, 0.0])
    },
    [0.8, 3.0],
    [0.0, 3.0],
    [1.0, 3.0],
    seed=42UL,
    target_value=1.0e-8,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-8)
  assert_eq(result.evaluations, calls.val)
  assert_eq(result.x[1], 3.0)
}

///|
test "Halton gradient MLSL is deterministic and respects local cancellation" {
  let calls = Ref(0)
  let result = @nlopt4m.mlsl_halton_projected_gradient(
    x => {
      calls.val += 1
      (x[0] * x[0], [2.0 * x[0]])
    },
    [0.8],
    [0.0],
    [1.0],
    samples_per_generation=1,
    max_evaluations=3,
    observer=event => if event.evaluations == 3 { Stop } else { Continue },
  )
  assert_true(result.termination is Cancelled)
  assert_eq(result.evaluations, 3)
  assert_eq(calls.val, 3)
  let target = @nlopt4m.mlsl_halton_projected_gradient(
    x => ((x[0] - 0.25) * (x[0] - 0.25), [2.0 * (x[0] - 0.25)]),
    [0.8],
    [0.0],
    [1.0],
    target_value=1.0e-8,
  )
  assert_true(target.termination is TargetReached)
  assert_true(target.value <= 1.0e-8)
}

///|
test "gradient MLSL validates local gradients and options before observation" {
  let calls = Ref(0)
  let observed = Ref(0)
  try
    @nlopt4m.mlsl_projected_gradient(
      x => {
        calls.val += 1
        if calls.val == 3 {
          (x[0], [])
        } else {
          (x[0], [1.0])
        }
      },
      [0.8],
      [0.0],
      [1.0],
      samples_per_generation=1,
      observer=_ => {
        observed.val += 1
        Continue
      },
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid local gradient")
  }
  assert_eq(calls.val, 3)
  assert_eq(observed.val, 2)
  let invalid_calls = Ref(0)
  try
    @nlopt4m.mlsl_projected_gradient(
      _ => {
        invalid_calls.val += 1
        (0.0, [0.0])
      },
      [0.0],
      [-1.0],
      [1.0],
      gradient_tolerance=0.0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid tolerance")
  }
  assert_eq(invalid_calls.val, 0)
}
