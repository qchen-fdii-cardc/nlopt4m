///|
suberror GlobalCallbackFailure {
  GlobalCallbackFailure
}

///|
test "local solver can retain its last accepted point on callback failure" {
  let calls = Ref(0)
  try
    @nlopt4m.minimize(
      x => {
        calls.val += 1
        if calls.val == 3 {
          raise GlobalCallbackFailure
        }
        (0.75 * x[0] * x[0], [1.5 * x[0]])
      },
      [1.0],
      recover_errors=true,
    )
  catch {
    @nlopt4m.LocalSearchFailure::Failed(source~, checkpoint~, evaluations~) => {
      assert_true(source is GlobalCallbackFailure)
      assert_eq(checkpoint.x, [-0.5])
      assert_eq(checkpoint.value, 0.1875)
      assert_eq(checkpoint.iterations, 1)
      assert_eq(evaluations, 3)
      assert_eq(calls.val, 3)
    }
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected checkpointed failure")
  }
}

///|
test "local solver keeps raw errors without a valid checkpoint" {
  try
    @nlopt4m.minimize(
      _ => raise GlobalCallbackFailure,
      [1.0],
      recover_errors=true,
    )
  catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected initial callback failure")
  }
  let calls = Ref(0)
  try
    @nlopt4m.minimize(
      x => {
        calls.val += 1
        if calls.val == 2 {
          raise GlobalCallbackFailure
        }
        (x[0] * x[0], [2.0 * x[0]])
      },
      [1.0],
    )
  catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unwrapped callback failure")
  }
}

///|
test "local solver checkpoints an exhausted line search" {
  try @nlopt4m.minimize(_ => (0.0, [-1.0]), [0.0], recover_errors=true) catch {
    @nlopt4m.LocalSearchFailure::Failed(source~, checkpoint~, evaluations~) => {
      assert_true(source is @nlopt4m.OptimizeError::LineSearchFailed)
      assert_eq(checkpoint.x, [0.0])
      assert_eq(checkpoint.iterations, 0)
      assert_eq(evaluations, 65)
    }
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected exhausted line search")
  }
}
