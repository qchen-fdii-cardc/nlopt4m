///|
suberror SqpCallbackError {
  CallbackFailed
}

///|
test "SQP propagates errors during feasibility restoration" {
  let calls = Ref(0)
  try
    @nlopt4m.sqp_with_restoration(
      x => {
        calls.val += 1
        if calls.val == 2 {
          raise SqpCallbackError::CallbackFailed
        }
        {
          value: x[0] * x[0],
          gradient: [2.0 * x[0]],
          constraints: {
            equalities: [x[0] * x[0] - 1.0, x[0] - 1.0],
            inequalities: [],
            equality_jacobian: [[2.0 * x[0]], [1.0]],
            inequality_jacobian: [],
          },
        }
      },
      [0.0],
    )
  catch {
    SqpCallbackError::CallbackFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
  assert_eq(calls.val, 2)
}
