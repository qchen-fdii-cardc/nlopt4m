///|
suberror ScalarCallbackError {
  CallbackFailed
}

///|
test "parabolic search handles flat functions and propagates callback errors" {
  let flat = @nlopt4m.minimize_scalar(_ => 1.0, -2.0, 3.0, algorithm=Parabolic)
  assert_true(flat.termination is IntervalTolerance)
  assert_eq(flat.value, 1.0)
  let calls = Ref(0)
  try
    @nlopt4m.minimize_scalar(
      _ => {
        calls.val += 1
        if calls.val == 3 {
          raise ScalarCallbackError::CallbackFailed
        }
        1.0
      },
      -2.0,
      3.0,
      algorithm=Parabolic,
    )
  catch {
    ScalarCallbackError::CallbackFailed => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback error")
  }
  assert_eq(calls.val, 3)
}
